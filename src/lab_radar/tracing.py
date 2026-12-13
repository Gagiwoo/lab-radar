"""Append-only JSONL execution trace.

One line per decision. The file is also the source the web inspector reads, so
every claim in the UI can be traced back to the reasoning that produced it.
"""

from __future__ import annotations

import hashlib
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:  # POSIX: serialise appends across processes (the server and the CLI)
    import fcntl
except ImportError:  # pragma: no cover - Windows keeps the in-process lock only
    fcntl = None

from .store import new_id, now_iso


GENESIS = "0" * 64


class TraceKeyError(ValueError):
    """The HMAC key cannot be read: nothing can be verified, and that is a failure."""


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A line with a key twice reads one way to a person (the first) and another to a
    parser (the last): an edit, not something this logger writes."""
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"a key appears twice ({next(k for k in keys if keys.count(k) > 1)}): an edited line")
    return dict(pairs)


class TraceLogger:
    def __init__(self, path: Path, anchor_path: Path | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A signed high-water mark kept in another directory (the state folder):
        # restoring an older log together with its older head still shows.
        self.anchor_path = Path(anchor_path) if anchor_path else None
        self._lock = threading.RLock()
        self._seq = self._count()

    def _count(self) -> int:
        if not self.path.exists():
            return 0
        with self.path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())

    @contextmanager
    def _file_lock(self):
        if fcntl is None:
            yield
            return
        with self.path.with_name(self.path.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _last(self) -> tuple[int, str]:
        """The seq and chain hash of the last record on disk, whoever wrote it."""
        if not self.path.exists():
            return 0, GENESIS
        with self.path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 262144))
            # Split on "\n" only: U+2028, U+0085 and friends inside a pasted title
            # are not record separators (str.splitlines would cut a record there).
            tail = handle.read().decode("utf-8", errors="ignore").split("\n")
        for line in reversed(tail):
            try:
                last = json.loads(line)
                return int(last.get("seq", 0)), str(last.get("hash") or GENESIS)
            except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
                continue
        return self._count(), GENESIS

    def _last_seq(self) -> int:
        return self._last()[0]

    # ----------------------------------------------------------- integrity
    @property
    def _key_path(self) -> Path:
        return self.path.with_name(".trace_key")

    @property
    def _head_path(self) -> Path:
        return self.path.with_name(self.path.name + ".head")

    def _key(self) -> bytes:
        """A per-home secret: the chain is an HMAC, so a forger without this file
        cannot recompute it (anyone who can read it can; see README, Limits)."""
        path = self._key_path
        if not path.exists():
            import os
            import secrets

            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w") as handle:
                    handle.write(secrets.token_hex(32))
            except FileExistsError:
                pass
        try:
            key = bytes.fromhex(path.read_text().strip())
        except (OSError, ValueError) as exc:
            raise TraceKeyError(f"the trace key file {path.name} is unreadable or damaged ({exc})") from exc
        if len(key) < 16:
            raise TraceKeyError(f"the trace key file {path.name} is too short to be the key this log was signed with")
        return key

    def _seal(self, record: dict[str, Any]) -> str:
        import hmac

        body = {k: v for k, v in record.items() if k != "hash"}
        payload = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hmac.new(self._key(), payload, hashlib.sha256).hexdigest()

    def _mac(self, body: dict[str, Any]) -> str:
        import hmac

        payload = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hmac.new(self._key(), b"head:" + payload, hashlib.sha256).hexdigest()

    def _read_head(self) -> dict[str, Any] | None:
        """The head as written, or None; a head whose MAC does not check is reported
        as forged by ``verify`` (it is signed with the same key as the lines)."""
        try:
            return json.loads(self._head_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _write_head(self, seq: int, digest: str, lines: int) -> None:
        import os

        head = {"seq": seq, "hash": digest, "lines": lines}
        head["mac"] = self._mac(head)
        tmp = self._head_path.with_name(self._head_path.name + ".tmp")
        tmp.write_text(json.dumps(head), encoding="utf-8")
        os.replace(tmp, self._head_path)

    def _read_anchor(self) -> dict[str, Any] | None:
        if self.anchor_path is None:
            return None
        try:
            return json.loads(self.anchor_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _write_anchor(self, seq: int, digest: str) -> None:
        import os

        if self.anchor_path is None:
            return
        anchor = {"seq": seq, "hash": digest}
        anchor["mac"] = self._mac({"anchor": anchor})
        self.anchor_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.anchor_path.with_name(self.anchor_path.name + ".tmp")
        tmp.write_text(json.dumps(anchor), encoding="utf-8")
        os.replace(tmp, self.anchor_path)

    def _check_anchor(self) -> str | None:
        """Why the log is older than the newest state this home has seen, or None."""
        anchor = self._read_anchor()
        if anchor is None:
            return None
        body = {"seq": anchor.get("seq"), "hash": anchor.get("hash")}
        if anchor.get("mac") != self._mac({"anchor": body}):
            return "the high-water mark in the state folder was rewritten without the key"
        for record in self.read():
            if record.get("seq") == body["seq"]:
                if record.get("hash") == body["hash"]:
                    return None
                break
        return (f"the log was rolled back: line {body['seq']} was written before, "
                "and the log on disk does not have it")

    def verify(self, referenced: set[str] | None = None) -> dict[str, Any]:
        """``referenced``: trace ids other records point at (approvals, holds, decisions,
        runs). One missing from the log means lines were removed, even if log and head
        were both replaced."""
        try:
            result = self._verify_chain()
        except TraceKeyError as exc:
            return {"ok": False, "lines": 0, "first_bad": None, "why": str(exc)}
        if result["ok"]:
            # A resealed chain is never silently green: it says when it was restarted
            # and why, and the archived log must still match the SHA-256 recorded then.
            restarts = [r for r in self.read() if r.get("kind") == "chain_restart"]
            if restarts:
                result["resealed"] = []
                for record in restarts:
                    archived = self.path.with_name(str(record.get("archived") or ""))
                    intact = archived.is_file() and hashlib.sha256(archived.read_bytes()).hexdigest() == record.get(
                        "archived_sha256"
                    )
                    result["resealed"].append({
                        "at": record.get("ts"), "archived": record.get("archived"), "archived_intact": intact,
                        "why_before": (record.get("verify_before") or {}).get("why"),
                    })
                    if not intact:
                        return {"ok": False, "lines": result["lines"], "first_bad": None,
                                "why": f"the log archived at reseal ({record.get('archived')}) was changed or removed",
                                "resealed": result["resealed"]}
            rolled_back = self._check_anchor()
            if rolled_back:
                return {"ok": False, "lines": result["lines"], "first_bad": None, "why": rolled_back}
        if result["ok"] and referenced:
            records = self.read()
            present = {r.get("trace_id") for r in records}
            # A resealed chain names the log it archived: its ids still count.
            for record in records:
                if record.get("kind") == "chain_restart" and record.get("archived"):
                    archived = self.path.with_name(str(record["archived"]))
                    if archived.exists():
                        for line in archived.read_text(encoding="utf-8", errors="ignore").split("\n"):
                            try:
                                present.add(json.loads(line).get("trace_id"))
                            except (json.JSONDecodeError, AttributeError):
                                continue
            missing = sorted(t for t in referenced if t and t not in present)
            if missing:
                return {"ok": False, "lines": result["lines"], "first_bad": None,
                        "why": f"{len(missing)} trace(s) your approvals or holds point at are not in the log "
                               f"(e.g. {missing[0]}): lines were removed"}
        return result

    def _verify_chain(self) -> dict[str, Any]:
        """Walk the chain. Every line must carry a valid HMAC over its content and
        the previous line's hash, and the last line must match the head file written
        with it, so a removed tail or an emptied file shows too."""
        head = self._read_head()
        previous, checked = GENESIS, 0
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as handle:
                for number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line, object_pairs_hook=_no_duplicate_keys)
                    except json.JSONDecodeError:
                        return {"ok": False, "lines": checked, "first_bad": number,
                                "why": "not JSON (a torn or edited line)"}
                    except ValueError as exc:
                        return {"ok": False, "lines": checked, "first_bad": number, "why": str(exc)}
                    if not isinstance(record, dict) or "hash" not in record:
                        return {"ok": False, "lines": checked, "first_bad": number, "why": "line has no hash"}
                    if record.get("prev") != previous:
                        return {"ok": False, "lines": checked, "first_bad": number,
                                "why": "chain broken (a line was removed, inserted or reordered)"}
                    if self._seal(record) != record["hash"]:
                        return {"ok": False, "lines": checked, "first_bad": number,
                                "why": "content changed after it was written"}
                    previous = record["hash"]
                    checked += 1
        if head is not None:
            body = {k: v for k, v in head.items() if k != "mac"}
            if head.get("mac") != self._mac(body):
                return {"ok": False, "lines": checked, "first_bad": None,
                        "why": "the head file was rewritten without the key"}
        if head is None:
            if checked:
                return {"ok": False, "lines": checked, "first_bad": None, "why": "head file missing"}
            return {"ok": True, "lines": 0, "first_bad": None}
        if head.get("hash") != previous or int(head.get("lines", -1)) != checked:
            return {"ok": False, "lines": checked, "first_bad": checked + 1,
                    "why": f"the log ends early: the head says {head.get('lines')} lines, the file has {checked}"}
        return {"ok": True, "lines": checked, "first_bad": None}

    def reseal(self) -> dict[str, Any]:
        """Repair path after a torn write or found tampering: the broken log is kept
        aside, untouched, and a new chain starts with a record that names it and its
        SHA-256. Nothing is rewritten in place."""
        import os

        with self._lock, self._file_lock():
            if not self.path.exists():
                return {"archived": None, "restart": None}
            report = self.verify()
            data = self.path.read_bytes()
            stamp = now_iso().replace(":", "").replace("+", "")
            archived = self.path.with_name(f"{self.path.stem}.{stamp}.broken.jsonl")
            os.replace(self.path, archived)
            if self._head_path.exists():
                os.replace(self._head_path, archived.with_name(archived.name + ".head"))
        entry = self.log({
            "kind": "chain_restart",
            "archived": archived.name,
            "archived_sha256": hashlib.sha256(data).hexdigest(),
            "verify_before": report,
        })
        return {"archived": str(archived), "restart": entry["trace_id"]}

    def log(self, record: dict[str, Any]) -> dict[str, Any]:
        # The seq comes from the file under a file lock, not from a per-process
        # counter, so a CLI run while the server is up never repeats a number.
        with self._lock, self._file_lock():
            last_seq, previous = self._last()
            head = self._read_head()
            if head is not None:
                body = {k: v for k, v in head.items() if k != "mac"}
                if head.get("mac") == self._mac(body) and head.get("hash") != previous:
                    # The file's last line is not the one the signed head names (a
                    # cut or edited tail). Chain from the head, so the gap stays
                    # visible to verify until a reseal, instead of healing over it.
                    last_seq, previous = int(head.get("seq", last_seq)), str(head["hash"])
            self._seq = last_seq + 1
            entry = {
                "trace_id": record.get("trace_id") or new_id("trc"),
                "seq": self._seq,
                "ts": record.get("ts") or now_iso(),
            }
            entry.update(record)
            entry.pop("hash", None)
            entry["prev"] = previous
            entry["hash"] = self._seal(entry)
            lines = int(head["lines"]) + 1 if head and head.get("hash") == previous else self._count() + 1
            with self.path.open("a", encoding="utf-8") as handle:
                # ensure_ascii: no raw line separator (U+2028, U+0085) ever lands in the file.
                handle.write(json.dumps(entry, ensure_ascii=True) + "\n")
            self._write_head(self._seq, entry["hash"], lines)
            self._write_anchor(self._seq, entry["hash"])
            return entry

    def read(
        self,
        limit: int | None = None,
        decision: str | None = None,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if decision and record.get("decision") != decision:
                    continue
                if run_id and record.get("run_id") != run_id:
                    continue
                records.append(record)
        if limit:
            records = records[-limit:]
        return records

    def count(self) -> int:
        with self._lock:
            return self._seq

"""Small JSON stores for the radar's own state.

Four files, each rewritten atomically: what the radar has already seen, what it
asked the researcher to approve, what they accepted into the reading queue, and
the preference weights that a rejection changes.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings

try:  # POSIX: one advisory lock shared by every process using this home
    import fcntl
except ImportError:  # pragma: no cover - Windows falls back to the in-process lock
    fcntl = None


class _StateLock:
    """Re-entrant in one process, exclusive across processes.

    The dashboard and ``lab-radar watch`` can run side by side on one home; every
    read-modify-write of a state file holds an advisory ``flock`` on
    ``state/.lock`` so neither loses the other's write.
    """

    def __init__(self, path: Path):
        self._path = path
        self._local = threading.RLock()
        self._depth = 0
        self._handle = None

    def __enter__(self) -> "_StateLock":
        self._local.acquire()
        if self._depth == 0 and fcntl is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self._path, "a+")
            fcntl.flock(self._handle, fcntl.LOCK_EX)
        self._depth += 1
        return self

    def __exit__(self, *exc: object) -> None:
        self._depth -= 1
        if self._depth == 0 and self._handle is not None:
            try:
                fcntl.flock(self._handle, fcntl.LOCK_UN)
            finally:
                self._handle.close()
                self._handle = None
        self._local.release()


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# Retention bounds (README, "Limits"): past these the oldest records go.
LEDGER_KEEP = 20_000          # seen papers: a duplicate older than this alerts again
DECIDED_KEEP = 2_000          # decided approvals: a revision of an older decision is new
NEGATIVE_TERMS_KEEP = 40      # learned negative terms per profile
RESOLVED_HOLDS_KEEP = 2_000   # queued or dismissed holds (open holds are never dropped)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.ensure()
        self._lock = _StateLock(self.settings.state_dir / ".lock")
        self._seed_ledger()
        self._ensure_defaults()

    # ------------------------------------------------------------------ files
    def _path(self, name: str) -> Path:
        return self.settings.state_dir / name

    def _read(self, name: str, default: dict[str, Any]) -> dict[str, Any]:
        path = self._path(name)
        if not path.exists():
            return json.loads(json.dumps(default))
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Set the damaged file aside before the next write replaces it, so
            # nothing is lost silently; the radar carries on from the default.
            path.replace(path.with_name(f"{path.name}.corrupt-{uuid.uuid4().hex[:6]}"))
            return json.loads(json.dumps(default))
        except OSError:
            return json.loads(json.dumps(default))

    def _write(self, name: str, value: dict[str, Any]) -> None:
        path = self._path(name)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def _ensure_defaults(self) -> None:
        with self._lock:
            for name, default in (
                ("approvals.json", {"items": []}),
                ("queue.json", {"items": []}),
                ("preferences.json", {"profiles": {}}),
                ("runs.json", {"runs": []}),
                ("ui.json", {"profile_id": "uav_rl", "seeded": False}),
                ("ledger.json", {"entries": []}),
            ):
                if not self._path(name).exists():
                    self._write(name, default)

    def _seed_ledger(self) -> None:
        with self._lock:
            path = self._path("ledger.json")
            if path.exists():
                return
            seed_file = self.settings.data_dir / "seed_ledger.json"
            entries: list[dict[str, Any]] = []
            if seed_file.exists():
                with seed_file.open("r", encoding="utf-8") as handle:
                    entries = list(json.load(handle).get("entries", []))
            self._write("ledger.json", {"entries": entries})

    # ------------------------------------------------------------------ ledger
    def ledger(self, profile_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            entries = list(self._read("ledger.json", {"entries": []})["entries"])
        if profile_id is None:
            return entries
        return [e for e in entries if e.get("profile_id") in (profile_id, None)]

    def add_ledger(self, entry: dict[str, Any]) -> None:
        with self._lock:
            data = self._read("ledger.json", {"entries": []})
            data["entries"].append(entry)
            data["entries"] = data["entries"][-LEDGER_KEEP:]
            self._write("ledger.json", data)

    def seen(self, profile_id: str, item_id: str, content_hash: str, run_id: str) -> dict[str, Any] | None:
        """Return a prior delivery of this item, ignoring the current run.

        An entry with the same content wins; otherwise the newest entry for the same
        id, so a revision is compared with the last version you saw, not the first.
        """
        entries = [e for e in self.ledger(profile_id) if e.get("run_id") != run_id]
        if content_hash:
            for entry in reversed(entries):
                if entry.get("content_hash") == content_hash:
                    return entry
        for entry in reversed(entries):
            if entry.get("item_id") == item_id:
                return entry
        return None

    def find_approval(
        self, profile_id: str, item_id: str, content_hash: str, statuses: set[str]
    ) -> dict[str, Any] | None:
        for approval in reversed(self.approvals(profile_id=profile_id)):
            if approval.get("status") not in statuses:
                continue
            if approval.get("item_id") == item_id or (
                content_hash and approval.get("content_hash") == content_hash
            ):
                return approval
        return None

    def supersede(self, profile_id: str, item_id: str, reason: str) -> list[str]:
        """A newer version replaces what was waiting on the old one."""
        closed: list[str] = []
        with self._lock:
            approvals = self._read("approvals.json", {"items": []})
            for approval in approvals["items"]:
                if (
                    approval.get("profile_id") == profile_id
                    and approval.get("item_id") == item_id
                    and approval.get("status") == "pending"
                ):
                    approval.update(status="superseded", decided_at=now_iso(), reason=reason)
                    closed.append(approval["id"])
            self._write("approvals.json", approvals)
            holds = self._read("holds.json", {"items": []})
            for hold in holds["items"]:
                if (
                    hold.get("profile_id") == profile_id
                    and hold.get("item_id") == item_id
                    and hold.get("status") == "open"
                ):
                    hold.update(status="superseded", resolved_at=now_iso(), note=reason)
                    closed.append(hold["id"])
            self._write("holds.json", holds)
        return closed

    # ------------------------------------------------------------------- holds
    # A HOLD is waiting on you. It lives here until you queue or dismiss it, so a
    # re-scan brings it back instead of hiding it as a duplicate.
    def holds(self, status: str | None = None, profile_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._read("holds.json", {"items": []})["items"])
        if status:
            items = [h for h in items if h.get("status") == status]
        if profile_id:
            items = [h for h in items if h.get("profile_id") == profile_id]
        return items

    def get_hold(self, hold_id: str) -> dict[str, Any] | None:
        return next((h for h in self.holds() if h.get("id") == hold_id), None)

    def open_hold(self, profile_id: str, item_id: str, content_hash: str) -> dict[str, Any] | None:
        for hold in self.holds(status="open", profile_id=profile_id):
            if hold.get("item_id") == item_id or (content_hash and hold.get("content_hash") == content_hash):
                return hold
        return None

    def save_hold(self, hold: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            data = self._read("holds.json", {"items": []})
            for index, existing in enumerate(data["items"]):
                if existing.get("id") == hold["id"]:
                    data["items"][index] = hold
                    break
            else:
                data["items"].append(hold)
            # Open holds are never dropped: only resolved ones age out.
            items = data["items"]
            open_items = [h for h in items if h.get("status") == "open"]
            closed = [h for h in items if h.get("status") != "open"][-RESOLVED_HOLDS_KEEP:]
            keep = {id(h) for h in open_items + closed}
            data["items"] = [h for h in items if id(h) in keep]
            self._write("holds.json", data)
        return hold

    def add_hold(self, hold: dict[str, Any]) -> dict[str, Any]:
        return self.save_hold(hold)

    def touch_hold(self, hold_id: str, trace_id: str) -> dict[str, Any] | None:
        hold = self.get_hold(hold_id)
        if hold is None:
            return None
        hold["last_seen"] = now_iso()
        hold["last_trace_id"] = trace_id
        return self.save_hold(hold)

    # --------------------------------------------------------------- approvals
    def approvals(self, status: str | None = None, profile_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._read("approvals.json", {"items": []})["items"])
        if status:
            items = [a for a in items if a.get("status") == status]
        if profile_id:
            items = [a for a in items if a.get("profile_id") == profile_id]
        return items

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        return next((a for a in self.approvals() if a.get("id") == approval_id), None)

    def approval_for_trace(self, trace_id: str) -> dict[str, Any] | None:
        return next((a for a in self.approvals() if a.get("trace_id") == trace_id), None)

    def save_approval(self, approval: dict[str, Any]) -> None:
        with self._lock:
            data = self._read("approvals.json", {"items": []})
            items = data["items"]
            for index, existing in enumerate(items):
                if existing.get("id") == approval["id"]:
                    items[index] = approval
                    break
            else:
                items.append(approval)
            # Keep the file finite: decided records older than the last DECIDED_KEEP go.
            # Revision checks read them, so the bound is generous and documented.
            decided = [a for a in items if a.get("status") != "pending"]
            pending = [a for a in items if a.get("status") == "pending"]
            data["items"] = sorted(
                pending + sorted(decided, key=lambda a: a.get("decided_at") or "")[-DECIDED_KEEP:],
                key=lambda a: a.get("created_at") or "",
            )
            self._write("approvals.json", data)

    # ------------------------------------------------------------------- queue
    def queue(self, profile_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._read("queue.json", {"items": []})["items"])
        if profile_id:
            items = [i for i in items if i.get("profile_id") == profile_id]
        return items

    def add_queue(self, item: dict[str, Any]) -> None:
        with self._lock:
            data = self._read("queue.json", {"items": []})
            if any(i.get("item_id") == item.get("item_id") and i.get("profile_id") == item.get("profile_id") for i in data["items"]):
                return
            data["items"].append(item)
            self._write("queue.json", data)

    def remove_queue(self, queue_id: str) -> dict[str, Any] | None:
        """Remove one queue item and return it (None when it was not there)."""
        with self._lock:
            data = self._read("queue.json", {"items": []})
            removed = next((i for i in data["items"] if i.get("id") == queue_id), None)
            if removed is None:
                return None
            data["items"] = [i for i in data["items"] if i.get("id") != queue_id]
            self._write("queue.json", data)
            return removed

    # -------------------------------------------------------------- preferences
    def preferences(self, profile_id: str) -> dict[str, Any]:
        with self._lock:
            store = self._read("preferences.json", {"profiles": {}})["profiles"]
        return store.get(profile_id, {"weights": {}, "negative_terms": []})

    def update_preferences(self, profile_id: str, weights: dict[str, float], negative_terms: list[str]) -> dict[str, Any]:
        with self._lock:
            data = self._read("preferences.json", {"profiles": {}})
            current = data["profiles"].get(profile_id, {"weights": {}, "negative_terms": []})
            merged_weights = dict(current.get("weights", {}))
            merged_weights.update(weights)
            merged_terms = list(current.get("negative_terms", []))
            for term in negative_terms:
                if term and term not in merged_terms:
                    merged_terms.append(term)
            data["profiles"][profile_id] = {
                "weights": merged_weights,
                "negative_terms": merged_terms[-NEGATIVE_TERMS_KEEP:],
                "updated_at": now_iso(),
            }
            self._write("preferences.json", data)
            return data["profiles"][profile_id]

    def revert_preferences(
        self, profile_id: str, weights: dict[str, tuple[float, float]], negative_terms: list[str]
    ) -> dict[str, Any]:
        """Undo one rejection: put each weight back (only if no later change moved it)
        and drop the negative terms it added. Returns what was restored and skipped."""
        restored: dict[str, Any] = {"weights": [], "negative_terms": [], "skipped": []}
        with self._lock:
            data = self._read("preferences.json", {"profiles": {}})
            current = data["profiles"].get(profile_id, {"weights": {}, "negative_terms": []})
            merged = dict(current.get("weights", {}))
            for cid, (to, back) in weights.items():
                if abs(float(merged.get(cid, -1)) - float(to)) < 1e-9:
                    merged[cid] = back
                    restored["weights"].append({"concept_id": cid, "to": back})
                else:
                    restored["skipped"].append(cid)
            terms = [t for t in current.get("negative_terms", []) if t not in negative_terms]
            restored["negative_terms"] = [t for t in negative_terms if t in current.get("negative_terms", [])]
            data["profiles"][profile_id] = {"weights": merged, "negative_terms": terms, "updated_at": now_iso()}
            self._write("preferences.json", data)
        return restored

    def reset_preferences(self, profile_id: str) -> None:
        with self._lock:
            data = self._read("preferences.json", {"profiles": {}})
            data["profiles"].pop(profile_id, None)
            self._write("preferences.json", data)

    # -------------------------------------------------------------------- runs
    def runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._read("runs.json", {"runs": []})["runs"])

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return next((r for r in self.runs() if r.get("run_id") == run_id), None)

    def latest_run(self, profile_id: str | None = None) -> dict[str, Any] | None:
        runs = [r for r in self.runs() if not profile_id or r.get("profile_id") == profile_id]
        return runs[-1] if runs else None

    def save_run(self, run: dict[str, Any]) -> None:
        with self._lock:
            data = self._read("runs.json", {"runs": []})
            data["runs"] = [r for r in data["runs"] if r.get("run_id") != run["run_id"]]
            data["runs"].append(run)
            data["runs"] = data["runs"][-40:]
            self._write("runs.json", data)

    # ------------------------------------------------------------ user profiles
    # These live in data/ rather than state/: a profile built from someone's own
    # bibliography is not throwaway demo state, and its papers must survive a
    # restart. They are git-ignored so a public repo never carries them.
    def _data_path(self, name: str) -> Path:
        return self.settings.data_dir / name

    def _read_data(self, name: str, default: dict[str, Any]) -> dict[str, Any]:
        path = self._data_path(name)
        if not path.exists():
            return json.loads(json.dumps(default))
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (json.JSONDecodeError, OSError):
            return json.loads(json.dumps(default))

    def _write_data(self, name: str, value: dict[str, Any]) -> None:
        path = self._data_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def user_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._read_data("user_profiles.json", {"profiles": []})["profiles"])

    def save_user_profile(
        self, profile: dict[str, Any], library: list[dict[str, Any]]
    ) -> dict[str, Any]:
        with self._lock:
            data = self._read_data("user_profiles.json", {"profiles": []})
            data["profiles"] = [p for p in data["profiles"] if p.get("id") != profile["id"]]
            data["profiles"].append(profile)
            self._write_data("user_profiles.json", data)

            library_data = self._read_data("user_library.json", {"items": []})
            library_data["items"] = [
                item for item in library_data["items"] if item.get("profile_id") != profile["id"]
            ] + list(library)
            self._write_data("user_library.json", library_data)
            return profile

    def delete_user_profile(self, profile_id: str) -> bool:
        with self._lock:
            data = self._read_data("user_profiles.json", {"profiles": []})
            before = len(data["profiles"])
            data["profiles"] = [p for p in data["profiles"] if p.get("id") != profile_id]
            if len(data["profiles"]) == before:
                return False
            self._write_data("user_profiles.json", data)

            library_data = self._read_data("user_library.json", {"items": []})
            library_data["items"] = [
                item for item in library_data["items"] if item.get("profile_id") != profile_id
            ]
            self._write_data("user_library.json", library_data)

            preferences = self._read("preferences.json", {"profiles": {}})
            preferences["profiles"].pop(profile_id, None)
            self._write("preferences.json", preferences)

            # Nothing may point at a profile that no longer exists: its pending
            # approvals and its reading-queue entries go with it.
            approvals = self._read("approvals.json", {"items": []})
            approvals["items"] = [a for a in approvals["items"] if a.get("profile_id") != profile_id]
            self._write("approvals.json", approvals)
            queue = self._read("queue.json", {"items": []})
            queue["items"] = [i for i in queue["items"] if i.get("profile_id") != profile_id]
            self._write("queue.json", queue)
            holds = self._read("holds.json", {"items": []})
            holds["items"] = [h for h in holds["items"] if h.get("profile_id") != profile_id]
            self._write("holds.json", holds)
            return True

    # ---------------------------------------------------------------------- ui
    def ui(self) -> dict[str, Any]:
        with self._lock:
            return self._read("ui.json", {"profile_id": "uav_rl", "seeded": False})

    def set_ui(self, **values: Any) -> dict[str, Any]:
        with self._lock:
            data = self._read("ui.json", {"profile_id": "uav_rl", "seeded": False})
            data.update(values)
            self._write("ui.json", data)
            return data

    # -------------------------------------------------------------- demo reset
    def reset_demo(self, profile_id: str) -> None:
        """Clear replay-derived state so the six-scene demo is reproducible.

        Live scans, approved reading-queue items and traces are untouched.
        """
        with self._lock:
            ledger = self._read("ledger.json", {"entries": []})
            ledger["entries"] = [
                e
                for e in ledger["entries"]
                if not (e.get("source") == "replay" and e.get("profile_id") == profile_id)
            ]
            self._write("ledger.json", ledger)

            approvals = self._read("approvals.json", {"items": []})
            removed_ids = {
                a["id"]
                for a in approvals["items"]
                if a.get("profile_id") == profile_id and a.get("demo")
            }
            approvals["items"] = [a for a in approvals["items"] if a.get("id") not in removed_ids]
            self._write("approvals.json", approvals)

            queue = self._read("queue.json", {"items": []})
            queue["items"] = [
                i
                for i in queue["items"]
                if not (i.get("profile_id") == profile_id and i.get("approval_id") in removed_ids)
            ]
            self._write("queue.json", queue)

            holds = self._read("holds.json", {"items": []})
            holds["items"] = [
                h for h in holds["items"] if not (h.get("profile_id") == profile_id and h.get("demo"))
            ]
            self._write("holds.json", holds)

            # Demo learning has its own namespace; live preferences are untouched.
            self.reset_preferences(f"demo:{profile_id}")

            runs = self._read("runs.json", {"runs": []})
            runs["runs"] = [
                r
                for r in runs["runs"]
                if not (r.get("profile_id") == profile_id and r.get("kind") == "demo")
            ]
            self._write("runs.json", runs)

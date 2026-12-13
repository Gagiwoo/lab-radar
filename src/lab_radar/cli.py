"""Command line entry points.

    lab-radar demo              run the six replay scenes for the active profile
    lab-radar scan              live arXiv scan with the profile query
    lab-radar traces            tail the JSONL trace log
    lab-radar status            engine mode, profile, counts
    lab-radar check             prove the model path: run the demo and show what the judge did
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from .config import Settings
from .engine import RadarEngine


def _print(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lab-radar", description="Personal research and CFP radar")
    parser.add_argument("--home", default=None, help="workspace root (defaults to the repository)")
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="score one pasted paper against a profile (offline)")
    score.add_argument("--profile", default=None)
    score.add_argument("--title", required=True)
    score.add_argument("--abstract", required=True)
    score.add_argument("--authors", default="", help="comma-separated, so a near copy by others is told apart")
    score.add_argument("--arxiv-id", default="")

    cfp = sub.add_parser(
        "cfp",
        help="check a call for papers: scope against your profile, and whether its sources agree",
    )
    cfp.add_argument("--profile", default=None)
    cfp.add_argument("--venue", default="")
    cfp.add_argument("--title", required=True)
    cfp.add_argument("--scope", required=True)
    cfp.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME|DEADLINE[|URL]",
        help="what one page says, e.g. 'workshop page|8 Jan 2027|https://…' (repeat per page)",
    )

    watch = sub.add_parser(
        "watch",
        help="run unattended: score papers dropped in an inbox folder, and scan arXiv every N minutes",
    )
    watch.add_argument("--profile", default=None)
    watch.add_argument(
        "--inbox",
        default=None,
        help="folder of .json {title, abstract} or .txt (title line, then abstract); "
        'a .json with "kind": "cfp" and {venue, title, scope, sources} is checked as a call for papers',
    )
    watch.add_argument("--every", type=float, default=0.0, help="minutes between arXiv scans (0: no scans)")
    watch.add_argument("--poll", type=float, default=5.0, help="seconds between inbox checks")
    watch.add_argument("--once", action="store_true", help="one pass, then exit")

    ev = sub.add_parser("eval", help="score the probe set in data/eval/<profile>.json and report reach")
    ev.add_argument("--profile", default="uav_rl")
    ev.add_argument(
        "--mode",
        choices=["scan", "paste"],
        default="scan",
        help="scan: feed the cases through live-scan batches, so the second-look cap applies "
        "(default); paste: score each case alone, as the Score-a-paper box does",
    )

    demo = sub.add_parser("demo", help="run the six deterministic replay scenes")
    demo.add_argument("--profile", default=None)
    demo.add_argument("--keep-state", action="store_true", help="do not reset demo state first")

    scan = sub.add_parser("scan", help="scan the live arXiv API")
    scan.add_argument("--profile", default=None)
    scan.add_argument("--query", default=None)
    scan.add_argument("--max", type=int, default=None)

    traces = sub.add_parser("traces", help="tail the execution log")
    traces.add_argument("--limit", type=int, default=10)
    traces.add_argument("--decision", default=None)

    sub.add_parser("status", help="engine and profile status")
    verify = sub.add_parser("verify", help="check the trace log's hash chain: was any line edited, removed or reordered?")
    verify.add_argument("--reseal", action="store_true",
                        help="after a failure: keep the broken log aside, untouched, and start a new chain that names it")

    check = sub.add_parser(
        "check",
        help="run the demo once and report whether the model judge (not the fallback) wrote the tables",
    )
    check.add_argument("--profile", default=None)

    args = parser.parse_args(argv)
    settings = Settings.load(args.home)
    try:
        engine = RadarEngine(settings)
    except FileNotFoundError as exc:
        print(
            f"lab-radar: {exc}. Point --home at a folder with config/profiles and data/ "
            "(the repository root works), or leave --home out.",
            file=sys.stderr,
        )
        return 2
    wanted = getattr(args, "profile", None)
    if wanted and wanted not in engine.profiles:
        print(
            f"unknown profile {wanted!r}; known: {', '.join(sorted(engine.profiles))}",
            file=sys.stderr,
        )
        return 2

    if args.command == "demo":
        run = engine.run_demo(args.profile, reset=not args.keep_state)
        feed = engine.feed(run["run_id"])
        _print(
            {
                "run_id": run["run_id"],
                "profile": feed["profile"]["label"],
                "stats": feed["stats"],
                "items": [
                    {
                        "decision": card["decision"],
                        "title": card["input"].get("title"),
                        "overlap": card["signals"].get("overlap"),
                        "reason": card["reason"],
                    }
                    for card in feed["items"]
                ],
            }
        )
        return 0

    if args.command == "scan":
        try:
            run = engine.run_live(args.profile, args.query, args.max)
        except Exception as exc:  # network, arXiv refusal, no cache yet
            print(
                f"arXiv scan failed: {exc}\n"
                "No cached response for this query yet, so there is nothing to fall back to. "
                "Check the network (export.arxiv.org) and run `lab-radar scan` again; "
                "`lab-radar demo` works offline.",
                file=sys.stderr,
            )
            return 1
        feed = engine.feed(run["run_id"])
        _print({"run_id": run["run_id"], "source": run["source"], "stats": feed["stats"]})
        return 0

    if args.command == "traces":
        for record in engine.tracer.read(limit=args.limit, decision=args.decision):
            print(
                f"#{record['seq']:>3} {record.get('decision', '-'):<16} "
                f"{(record.get('scene') or record.get('kind', '')):<28} "
                f"{(record.get('input') or {}).get('title', '')[:70]}"
            )
        return 0

    if args.command == "status":
        _print(engine.status())
        return 0

    if args.command == "check":
        return _check(engine, args.profile)

    if args.command == "verify":
        if args.reseal:
            _print(engine.tracer.reseal())
        result = engine.verify_traces()
        _print(result)
        return 0 if result["ok"] else 1

    if args.command == "watch":
        return _watch(engine, args)

    if args.command == "eval":
        return _eval(settings, args.profile, args.mode)

    if args.command == "cfp":
        try:
            run = engine.score_cfp(args.profile, args.venue, args.title, args.scope, _parse_sources(args.source))
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        card = engine.feed(run["run_id"])["items"][0]
        print(json.dumps({
            "decision": card["decision"],
            "overlap": card["signals"].get("overlap"),
            "reason": card["reason"],
            "check": card["check_items"],
            "approval": (card["approval"] or {}).get("id"),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "score":
        try:
            run = engine.score_paper(
                args.profile, args.title, args.abstract, args.arxiv_id,
                authors=[a.strip() for a in args.authors.split(",") if a.strip()],
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        card = engine.feed(run["run_id"])["items"][0]
        print(json.dumps({
            "decision": card["decision"],
            "overlap": card["signals"].get("overlap"),
            "verdict": (card.get("judgement") or {}).get("verdict"),
            "judged_by": card.get("engine"),
            "reason": card["reason"],
        }, ensure_ascii=False, indent=2))
        return 0

    return 1


def _read_inbox_file(path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if str(data.get("kind", "")).lower() == "cfp":
            return {
                "kind": "cfp",
                "venue": str(data.get("venue", "")),
                "title": str(data.get("title", "")),
                "scope": str(data.get("scope", "")),
                "sources": list(data.get("sources", [])),
            }
        authors = data.get("authors") or []
        if isinstance(authors, str):
            authors = [a.strip() for a in re.split(r",| and ", authors) if a.strip()]
        return {
            "kind": "paper",
            "title": str(data.get("title", "")),
            "abstract": str(data.get("abstract", "")),
            "authors": [str(a) for a in authors][:50],
            "arxiv_id": str(data.get("arxiv_id") or data.get("eprint") or ""),
        }
    title, _, abstract = text.strip().partition("\n")
    return {"kind": "paper", "title": title.strip(), "abstract": abstract.strip()}


def _parse_sources(values: list[str]) -> list[dict]:
    sources = []
    for value in values:
        parts = [part.strip() for part in value.split("|")]
        entry = {"name": parts[0] or f"source {len(sources) + 1}"}
        if len(parts) > 1 and parts[1]:
            entry["deadline"] = parts[1]
        if len(parts) > 2 and parts[2]:
            entry["url"] = parts[2]
        sources.append(entry)
    return sources


def _report(engine: RadarEngine, run: dict, label: str) -> None:
    for card in engine.feed(run["run_id"])["items"]:
        if card["decision"] in {"SILENT", "SILENT_DUPLICATE"}:
            line = f"  {card['decision']:<16} {card['input'].get('title', '')[:60]}"
        else:
            line = f"* {card['decision']:<16} {card['input'].get('title', '')[:60]}  — {card['reason'][:90]}"
        print(f"[{label}] {line}", flush=True)


def _watch(engine: RadarEngine, args) -> int:
    """The radar without a button: an inbox folder and/or a timed arXiv scan.

    Every decision still goes through the same gates and the same approval inbox;
    nothing is queued without a tap in the dashboard.
    """
    import time
    from pathlib import Path

    if not args.inbox and args.every <= 0:
        print("watch needs --inbox DIR and/or --every MINUTES", file=sys.stderr)
        return 2
    inbox = Path(args.inbox).expanduser() if args.inbox else None
    if inbox:
        for sub in ("done", "failed"):
            (inbox / sub).mkdir(parents=True, exist_ok=True)
    profile = engine.profile(args.profile)
    print(f"watching for {profile.label}: inbox={inbox or '-'} scan every={args.every or '-'} min", flush=True)
    next_scan = 0.0
    try:
        while True:
            if inbox:
                for path in sorted(p for p in inbox.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() in {".json", ".txt"}):
                    try:
                        entry = _read_inbox_file(path)
                        if entry["kind"] == "cfp":
                            run = engine.score_cfp(
                                profile.id, entry["venue"], entry["title"], entry["scope"], entry["sources"]
                            )
                        else:
                            run = engine.score_paper(
                                profile.id, entry["title"], entry["abstract"], str(entry.get("arxiv_id") or ""),
                                authors=[str(a) for a in (entry.get("authors") or []) if str(a).strip()],
                            )
                        _report(engine, run, f"inbox {path.name}")
                        path.rename(inbox / "done" / path.name)
                    except Exception as exc:  # a bad file never stops the watcher
                        print(f"[inbox {path.name}] skipped: {exc}", file=sys.stderr, flush=True)
                        path.rename(inbox / "failed" / path.name)
            if args.every > 0 and time.monotonic() >= next_scan:
                try:
                    _report(engine, engine.run_live(profile.id), "arxiv")
                except Exception as exc:
                    print(f"[arxiv] scan failed: {exc}; next try in {args.every:g} min", file=sys.stderr, flush=True)
                next_scan = time.monotonic() + args.every * 60
            if args.once:
                return 0
            time.sleep(max(0.5, args.poll))
    except KeyboardInterrupt:
        print("stopped", flush=True)
        return 0


def _eval(settings: Settings, profile_id: str, mode: str = "scan") -> int:
    """Run the probe set through a throwaway copy of the home, so nothing is stored.

    ``scan`` mode mixes the cases (a fixed shuffle) into batches the size of one
    live scan and feeds them through the real scan path with a stubbed arXiv
    search, so the second-look budget per scan applies exactly as it would live.
    ``paste`` mode scores each case alone. Reports, per split, how many real
    collisions surfaced (ACT or HOLD) and how many noise papers did.
    """
    import random
    import shutil
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    from .models import Paper

    source = settings.data_dir / "eval" / f"{profile_id}.json"
    if not source.exists():
        print(f"no probe set at {source}", file=sys.stderr)
        return 1
    cases = json.loads(source.read_text(encoding="utf-8"))["cases"]
    for index, case in enumerate(cases):
        case["_id"] = f"eval-{index:03d}"
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        shutil.copytree(settings.data_dir, home / "data")
        shutil.copytree(settings.profiles_dir.parent, home / "config")
        scratch = Settings.load(home)
        scratch.llm = settings.llm
        scratch.second_look = settings.second_look
        engine = RadarEngine(scratch)
        batch = max(1, scratch.max_live_items)
        print(
            f"judge   {engine.judges.status()['mode']}   profile {profile_id}   mode {mode}"
            + (f" (batches of {batch}, second look {scratch.second_look} per scan)" if mode == "scan" else "")
            + "\n"
        )
        cards: dict[str, dict] = {}
        if mode == "paste":
            for case in cases:
                run = engine.score_paper(profile_id, case["title"], case["abstract"])
                cards[case["_id"]] = engine.feed(run["run_id"])["items"][0]
        else:
            order = list(cases)
            random.Random(7).shuffle(order)
            for start in range(0, len(order), batch):
                chunk = order[start : start + batch]
                papers = [
                    Paper(arxiv_id=c["_id"], title=c["title"], abstract=c["abstract"], published="2026-12-01")
                    for c in chunk
                ]
                engine.arxiv.search = lambda query, max_results=12, _p=papers: SimpleNamespace(
                    papers=_p, source="eval", query=query, warning=None, total=len(_p)
                )
                feed = engine.feed(engine.run_live(profile_id)["run_id"])
                for card in feed["items"]:
                    cards[(card.get("input") or {}).get("id") or card.get("item_id")] = card
        tally: dict[str, dict[str, list[int]]] = {}
        for case in cases:
            card = cards.get(case["_id"]) or {"decision": "MISSING", "signals": {}}
            surfaced = card["decision"] in {"ACT", "HOLD"}
            split = case.get("split", "all")
            bucket = tally.setdefault(split, {"collides": [0, 0], "noise": [0, 0]})[case["expect"]]
            bucket[0] += int(surfaced)
            bucket[1] += 1
            mark = "ok  " if surfaced == (case["expect"] == "collides") else "MISS"
            looked = " (read anyway)" if (card.get("gate") or {}).get("second_look") else ""
            print(
                f"  {mark} {split:<9} {case['expect']:<8} {card['decision']:<16} "
                f"{(card['signals'] or {}).get('overlap', 0):.2f}  {case['title'][:58]}{looked}"
            )
    print()
    for split, rows in tally.items():
        hit, total = rows["collides"]
        noise, noise_total = rows["noise"]
        print(f"{split:<9} collisions surfaced {hit}/{total} · noise surfaced {noise}/{noise_total}")
    return 0


def _check(engine: RadarEngine, profile_id: str | None) -> int:
    """One command for "run it once with a key": which judge ran, and did it hold.

    Exit 0: every candidate that cleared the gates was judged by the model path,
    with its quotes verified. Exit 1: a candidate fell back to the deterministic
    writer (the reason is printed). Exit 2: no model path is configured at all.
    """
    judge = engine.judges.status()
    print(f"judge   {judge['mode']}  ({judge['detail']})")
    if judge["mode"] == "deterministic":
        print(
            "\nNo model path is active. Put ANTHROPIC_API_KEY in .env (and install the "
            "[llm] extra), then run `lab-radar check` again."
        )
        return 2

    run = engine.run_demo(profile_id, reset=True)
    feed = engine.feed(run["run_id"])
    traces = {t["trace_id"]: t for t in feed.get("traces", [])}
    print(f"profile {feed['profile']['label']}  ·  run {run['run_id']}\n")

    judged = failed = 0
    for card in feed["items"]:
        if card.get("llm_calls", 0) == 0 and not (card.get("engine") or "").startswith("heuristic"):
            print(f"  {card['decision']:<17} no model call  ·  {card['input'].get('title', '')[:60]}")
            continue
        judged += 1
        trace = traces.get(card["trace_id"], {})
        fallback = (trace.get("reasoning") or {}).get("fallback")
        tokens = card.get("tokens") or {}
        tools = [
            t["name"]
            for t in trace.get("tools", [])
            if not t["name"].startswith(("judge.", "event.", "library.", "concept.", "ledger.", "approval."))
        ]
        ok = not fallback and card.get("engine") == judge["mode"]
        failed += 0 if ok else 1
        print(f"  {card['decision']:<17} {'OK  ' if ok else 'FAIL'} {card.get('engine')}  ·  {card['input'].get('title', '')[:60]}")
        print(
            f"  {'':<17}      model rounds {card.get('llm_calls', 0)}  ·  tokens "
            f"{tokens.get('input', 0)} in / {tokens.get('output', 0)} out  ·  quotes "
            f"{(card.get('judgement') or {}).get('citation_check', '-')}"
        )
        if tools:
            print(f"  {'':<17}      tools {', '.join(tools)}")
        if fallback:
            print(f"  {'':<17}      fell back: {fallback}")

    print(
        f"\n{judged - failed}/{judged} candidate(s) judged by {judge['mode']}; "
        f"traces in {engine.tracer.path}"
    )
    # The demo is also the evidence for act / silence / hold / reject: with a live
    # model in the loop, say so if one of the four did not happen.
    seen = {card["decision"] for card in feed["items"]}
    outcomes = {
        "ACT": bool(seen & {"ACT", "REJECTED"}),
        "SILENT": bool(seen & {"SILENT", "SILENT_DUPLICATE"}),
        "HOLD": "HOLD" in seen,
        "REJECTED": "REJECTED" in seen,
    }
    missing = [name for name, ok in outcomes.items() if not ok]
    print("outcomes " + "  ".join(f"{name} {'yes' if ok else 'MISSING'}" for name, ok in outcomes.items()))
    for note in run.get("notes") or []:
        print(f"  note: {note}")
    return 0 if judged and not failed and not missing else 1


if __name__ == "__main__":
    sys.exit(main())

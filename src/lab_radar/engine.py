"""The radar engine: gates, one judgement, an approval gate, one trace line.

The pipeline is a small state machine. LangGraph runs it when the package is
installed (``orchestrator: langgraph``); the identical node functions also run
in a plain sequential loop, so a clean clone with no optional dependencies
behaves the same and the tests compare both paths.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from . import scoring, textutil
from .arxiv_client import ArxivClient
from .bibtex import entry_index, find_existing, parse_bibtex, to_bibtex, unique_key
from .config import Settings
from . import profiles as profiles_module
from .models import Item, Judgement, Profile, Signals
from .judges import JudgeChain, heuristic_judgement, injection_signs, rule_verdict
from .profiles import library_for, load_library, load_scenarios, pack_for
from .store import Store, new_id, now_iso
from .tracing import TraceLogger


OFF_TOPIC_LEXICAL = 0.10
# A revision of a paper you already decided on is raised again only if less than
# this share of its words is unchanged.
MATERIAL_REVISION = 0.85


# Words from pasted markup are never learned as topics ("<img src=x onerror=alert(1)>").
_MARKUP_WORDS = frozenset(
    "img src onerror onload alert script href http https www html div span javascript "
    "style class iframe svg".split()
)
# Words that describe research in general; a rejection never learns them as negatives.
_NUMBER_WORDS = set(
    "one two three four five six seven eight nine ten eleven twelve twenty thirty hundred "
    "first second third fourth fifth again once twice".split()
)
# Words too common to name a topic: "vehicle" is in every "unmanned aerial vehicle" paper.
_TOO_COMMON = set(
    "vehicle vehicles unmanned aerial robot robots agent agents avoid avoids avoiding avoided "
    "proposed propose scheme schemes technique techniques performance efficient effective "
    "improved improve novel new existing different various several data time".split()
)
_GENERIC_RESEARCH_WORDS = _NUMBER_WORDS | _TOO_COMMON | {
    "paper", "work", "method", "approach", "model", "modelling", "modeling", "result", "study",
    "analysis", "framework", "system", "problem", "propose", "show", "baseline", "comparison",
    "experiment", "evaluation", "already", "cover", "covered", "scope", "next", "angle", "axis",
}


# Words whose appearance or disappearance can turn a result around, however few
# words change: "improves" → "does not improve", "increases" → "decreases", a
# withdrawal notice. Any change in them, or in a number, makes a revision material.
_REVERSAL_WORDS = frozenset(
    "not no never without cannot fails fail failed unable hardly rarely "
    "increase increases increased decrease decreases decreased improve improves improved "
    "worsen worsens worsened degrade degrades degraded outperform outperforms underperform "
    "underperforms higher lower faster slower better worse more less "
    "retract retracted retraction withdraw withdrawn withdrawal erratum error incorrect "
    "minimum maximum min max upper lower minimal maximal "
    "gain gains loss losses all every each none some one only any few most "
    "flawed superseded supersedes invalid wrong mistake refute refutes "
    "well poorly converge converges converged diverge diverges diverged win wins lose loses "
    "off succeed succeeds fail pulled "
    "robust fragile accurate inaccurate optimal suboptimal offline online false untrue erroneous "
    "centralized decentralized centralised decentralised distributed single multi multiple "
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen twenty thirty forty fifty hundred thousand dozen".split()
)
# A withdrawal in other words or another language: "the authors have pulled this
# manuscript", "이 논문을 철회합니다", "撤回".
_WITHDRAWAL = re.compile(
    r"\b(?:pulled|taken down|no longer (?:valid|available)|do(?:es)? not stand)\b|철회|취소|撤回|撤稿|取り下げ",
    re.IGNORECASE,
)

# A prefix that turns a word into its opposite: "stable" → "unstable" is two
# letters, but not a typo.
_NEGATING_PREFIXES = ("un", "in", "im", "il", "ir", "non", "dis", "non-", "mis", "sub", "anti", "de")

# A number with its sign and unit: "40 ms" → "40 s", "12 %" → "−12 %", "12x".
_QUANTITY = re.compile(
    r"([-−–+]?)\s?(\d+(?:\.\d+)?)\s*(%|×|x\b|[a-zμ]{1,4}\b(?:/[a-z]{1,3}\b)?)?"
)


def _negated_pair(a: str, b: str) -> bool:
    short, long_ = sorted((a, b), key=len)
    return any(long_ == p + short for p in _NEGATING_PREFIXES)


def _quantities(text: str) -> list[str]:
    found = []
    for sign, number, unit in _QUANTITY.findall(text.lower().replace("−", "-").replace("–", "-")):
        unit = unit or ""
        if unit and unit not in {"%", "×", "x"} and unit not in _UNITS:
            unit = ""
        found.append(f"{'-' if sign == '-' else ''}{number}{unit}")
    return found


_UNITS = frozenset(
    "ms s sec min h hr hrs m km cm mm nm um μm kg g mg hz khz mhz ghz w kw mw v mv a ma j kj "
    "db deg rad m/s km/h mph fps n nm kn ns us μs gb mb kb tb".split()
)


def _reversal_changes(before: str, after: str) -> list[str]:
    """Reversal words and numbers whose count differs between two versions."""
    from collections import Counter

    def marks(text: str) -> Counter:
        words = re.findall(r"[a-z]+(?:'t)?|\d+(?:\.\d+)?", text.lower().replace("’", "'"))
        found = Counter()
        for word in words:
            if word.endswith("'t"):
                found["not"] += 1
            elif word in _REVERSAL_WORDS or word[0].isdigit():
                found[word] += 1
        return found

    a, b = marks(before), marks(after)
    changed = sorted(w for w in set(a) | set(b) if a[w] != b[w])
    # Units and signs: "40 ms" → "40 s" keeps the number but not the claim.
    qa, qb = Counter(_quantities(before)), Counter(_quantities(after))
    changed += sorted(q for q in set(qa) | set(qb) if qa[q] != qb[q] and q not in changed)
    # "stable" → "unstable", "feasible" → "infeasible": a negating prefix added or dropped.
    words_a = set(re.findall(r"[a-z][a-z-]+", before.lower()))
    words_b = set(re.findall(r"[a-z][a-z-]+", after.lower()))
    for old in words_a - words_b:
        for new in words_b - words_a:
            if _negated_pair(old, new):
                changed.append(f"{old} → {new}")
    if len(_WITHDRAWAL.findall(after)) > len(_WITHDRAWAL.findall(before)):
        changed.append("withdrawal: " + _WITHDRAWAL.findall(after)[0])
    return list(dict.fromkeys(changed))[:6]


_RESULT_CUES = frozenset(
    "result results show shows showed find finds found report reports achieve achieves "
    "reduce reduces reduced improve improves improved outperform outperforms evaluate "
    "evaluated evaluation experiment experiments simulation simulations flight flights "
    "hardware real-world benchmark baseline baselines satisfy satisfies satisfied violate "
    "violates violated guarantee guarantees prove proves accuracy error success rate "
    "beat beats than".split()
)


def _close(a: str, b: str) -> bool:
    """Within two edits: a typo fix, not a different word (nor its negation)."""
    if _negated_pair(a, b):
        return False
    if abs(len(a) - len(b)) > 2:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] <= 2


def _result_changes(before: str, after: str) -> list[str]:
    """Words taken out of a sentence that states a result (a number or a result cue).

    "reduces … by 12 %" → "raises … by 12 %", "satisfied" → "violated", "in
    simulation" → "in real flight tests": few words change, but the claim does.
    A typo fix (two edits or fewer) and pure additions are not counted here.
    The title line is not a result sentence ("turn-rate" in a new title is not a
    reworded result); a retraction in it is caught by ``_reversal_changes``.
    """
    if "\n" in before and "\n" in after:
        before, after = before.split("\n", 1)[1], after.split("\n", 1)[1]
    after_words = set(re.findall(r"[a-z]+", after.lower()))
    added = after_words - set(re.findall(r"[a-z]+", before.lower()))
    removed: list[str] = []
    for sentence in textutil.sentences(before):
        words = re.findall(r"[a-z]+", sentence.lower())
        if not (re.search(r"\d", sentence) or _RESULT_CUES & set(words)):
            continue
        for word in words:
            if len(word) < 3 or word in after_words or word in removed:
                continue
            if any(_close(word, new) for new in added):
                continue
            removed.append(word)
    # Same words, different order: "our planner beats the baseline" → "the baseline
    # beats our planner". A result sentence that is gone, with nothing in the new
    # version within a typo of it, has changed even if no word did.
    import difflib

    def fold(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

    after_sentences = [fold(x) for x in textutil.sentences(after)]
    for sentence in textutil.sentences(before):
        words = re.findall(r"[a-z]+", sentence.lower())
        if not (re.search(r"\d", sentence) or _RESULT_CUES & set(words) or {"beat", "beats", "than"} & set(words)):
            continue
        old = fold(sentence)
        if old in after_sentences:
            continue
        if not any(difflib.SequenceMatcher(None, old, new).ratio() >= 0.97 for new in after_sentences):
            removed.append("reworded: " + sentence.strip()[:60])
    # A sentence added that states a result or takes one back: "Real flight tests
    # confirm it", "Our main theorem is flawed and this article is superseded".
    before_sentences = [fold(x) for x in textutil.sentences(before)]
    for sentence in textutil.sentences(after):
        new = fold(sentence)
        if new in before_sentences or any(
            difflib.SequenceMatcher(None, new, old).ratio() >= 0.97 for old in before_sentences
        ):
            continue
        words = set(re.findall(r"[a-z]+", sentence.lower()))
        if re.search(r"\d", sentence) or (_RESULT_CUES | _RETRACTION) & words:
            removed.append("added: " + sentence.strip()[:60])
    return list(dict.fromkeys(removed))[:6]


_RETRACTION = frozenset(
    "flawed superseded supersedes retract retracted retraction withdraw withdrawn erratum "
    "incorrect invalid wrong mistake error errors confirm confirms confirmed refute refutes".split()
)


def _read_exact(path: Path) -> str:
    """The file as it is on disk: CRLF stays CRLF (no universal-newline translation)."""
    if not path.exists():
        return ""
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.read()


def _atomic_write(path: Path, text: str) -> None:
    """Write through a temporary file and rename: a crash leaves the old file whole."""
    import os
    import tempfile

    # A symlinked references.bib (into a paper repo, a synced folder) is written
    # through: the link stays a link and its target gets the change.
    path = Path(os.path.realpath(path))
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _shared_authors(theirs: list[str], mine: list[str]) -> list[str]:
    """Authors on both lists: same surname, and the same given name.

    "Doyun Kim" = "D. Kim" = "Kim, Doyun" (an initial agrees with a full name), but
    "Dongho Kim" is not "Doyun Kim": when both sides spell the given name out, it has
    to match. A namesake's near copy is exactly the scoop this check exists for.
    """

    def parts(name: str) -> tuple[str, str]:
        name = str(name).strip()
        if "," in name:
            last, first = name.split(",", 1)
        else:
            words = name.split()
            last, first = (words[-1], " ".join(words[:-1])) if words else ("", "")
        last = re.sub(r"[^a-z]", "", last.lower())
        given = re.findall(r"[a-z]+", first.lower())  # "J.H." → j, h; "Jae-Hyun" → jae, hyun
        return last, tuple(given)

    def same(a: tuple[str, tuple], b: tuple[str, tuple]) -> bool:
        if not a[0] or a[0] != b[0] or not a[1] or not b[1]:
            return False
        if all(len(g) == 1 for g in a[1]) or all(len(g) == 1 for g in b[1]):
            # Initials: every initial has to agree ("J.H. Park" is "Jae-Hyun Park",
            # not "Jiwoo Park"). Unsure means not the same: the paper is held.
            return [g[0] for g in a[1]] == [g[0] for g in b[1]]
        return a[1] == b[1]

    mine_parts = [parts(n) for n in mine]
    shared = []
    full = False
    for name in theirs:
        p = parts(name)
        for m in mine_parts:
            if same(p, m):
                shared.append(str(name).strip())
                full = full or (not all(len(g) == 1 for g in p[1]) and not all(len(g) == 1 for g in m[1]))
                break
    shared = sorted(dict.fromkeys(shared))
    # One author matched by initials alone ("J. Park") is too weak to call a near
    # copy yours: it takes a full given name, or two authors in common.
    return shared if (full or len(shared) >= 2) else []


def pref_key(source: str, profile_id: str) -> str:
    """Demo learning is kept apart so a replay never rewrites live preferences."""
    return f"demo:{profile_id}" if source == "replay" else profile_id


@dataclass
class RunContext:
    run_id: str
    profile: Profile
    item: Item
    source: str = "replay"
    scenario: dict[str, Any] | None = None
    trace_id: str = field(default_factory=lambda: new_id("trc"))
    signals: Signals | None = None
    judgement: Judgement | None = None
    decision: str = ""
    reason: str = ""
    steps: list[dict[str, str]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: int = 0
    tokens: dict[str, int] = field(
        default_factory=lambda: {"input": 0, "output": 0, "total": 0}
    )
    stopped: bool = False
    gate: dict[str, Any] = field(default_factory=dict)
    action: dict[str, Any] = field(default_factory=dict)
    approval: dict[str, Any] | None = None
    fallback_reason: str | None = None
    check_items: list[str] = field(default_factory=list)
    cross_profile: list[dict[str, Any]] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)
    # True for the page-load seed: the deterministic judge only, no model call.
    deterministic: bool = False
    # True when this item gets a model's second look even though the score silenced
    # it: the lexical score can miss a paper that says the same thing in other words.
    second_look: bool = False

    def step(self, name: str, detail: str) -> None:
        self.steps.append({"step": name, "detail": detail})


class _GraphState(TypedDict):
    ctx: RunContext


class _ApprovalState(TypedDict, total=False):
    approval_id: str
    decision: dict[str, Any]
    outcome: dict[str, Any]


class RadarEngine:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.load()
        self.store = Store(self.settings)
        self.tracer = TraceLogger(self.settings.trace_path, anchor_path=self.settings.state_dir / "trace_anchor.json")
        self.profiles, user_library = profiles_module.load_all_profiles(self.settings)
        self.library_all = load_library(self.settings) + user_library
        self.scenarios = load_scenarios(self.settings)
        self.judges = JudgeChain(self.settings, self.library_all)
        self.arxiv = ArxivClient(self.settings)
        self._graph = self._build_graph()
        self.orchestrator = "langgraph" if self._graph is not None else "sequential"
        self._approval_results: dict[str, dict[str, Any]] = {}
        self._approval_errors: dict[str, Exception] = {}
        self._approval_graph = self._build_approval_graph()

    # ------------------------------------------------------------------ public
    def profile(self, profile_id: str | None = None) -> Profile:
        pid = profile_id or self.store.ui().get("profile_id") or next(iter(self.profiles))
        return self.profiles.get(pid) or next(iter(self.profiles.values()))

    def library(self, profile: Profile) -> list[dict[str, Any]]:
        return library_for(profile, self.library_all)

    def status(self) -> dict[str, Any]:
        return {
            "engine": "lab-radar",
            "orchestrator": self.orchestrator,
            "approval_gate": (
                f"langgraph interrupt/resume, {getattr(self, 'approval_checkpointer', 'memory')} checkpointer"
                if getattr(self, "_approval_graph", None) is not None
                else "direct (no LangGraph)"
            ),
            "judge": self.judges.status(),
            "active_profile": self.profile().id,
            "trace_count": self.tracer.count(),
            "arxiv": "export.arxiv.org",
        }

    def reload_profiles(self) -> None:
        """Pick up profiles and papers created since startup (no restart needed)."""
        self.profiles, user_library = profiles_module.load_all_profiles(self.settings)
        self.library_all = load_library(self.settings) + user_library
        self.judges = JudgeChain(self.settings, self.library_all)

    def has_pack(self, profile_id: str) -> bool:
        return bool(pack_for(profile_id, self.scenarios))

    def create_profile(
        self,
        *,
        display_name: str,
        role: str = "",
        field: str = "",
        label: str | None = None,
        query: str = "",
        keywords: list[str] | None = None,
        papers: list[dict[str, Any]] | None = None,
    ) -> Profile:
        profile, library = profiles_module.build_profile(
            display_name=display_name,
            role=role,
            field=field,
            label=label,
            query=query,
            keywords=keywords,
            papers=papers or [],
        )
        self.store.save_user_profile(profile, library)
        self.reload_profiles()
        return self.profiles[profile["id"]]

    def delete_profile(self, profile_id: str) -> bool:
        custom = {p.id for p in self.profiles.values() if p.custom}
        if profile_id not in custom:
            raise KeyError(f"{profile_id} is not a user-created profile")
        removed = self.store.delete_user_profile(profile_id)
        self.reload_profiles()
        if self.store.ui().get("profile_id") == profile_id:
            # Another profile of yours first; a demo persona only if you have none left.
            fallback = next((p.id for p in self.profiles.values() if p.custom), None) or next(
                (p.id for p in self.profiles.values() if not p.custom), None
            )
            if fallback:
                self.store.set_ui(profile_id=fallback)
        return removed

    def resolve_papers(
        self, bibtex_text: str = "", arxiv_ids: list[str] | None = None
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Turn a pasted .bib and/or arXiv ids into paper dicts (one network call)."""
        papers = parse_bibtex(bibtex_text) if (bibtex_text or "").strip() else []
        warning: str | None = None
        ids = [i.strip() for i in (arxiv_ids or []) if i.strip()]
        if ids:
            try:
                result = self.arxiv.fetch_by_ids(ids)
                papers.extend(dict(paper.__dict__, source="arxiv") for paper in result.papers)
                if result.warning:
                    warning = result.warning
                found = {paper.arxiv_id.split("v")[0] for paper in result.papers}
                missing = [i for i in ids if i.split("v")[0] not in found]
                if missing:
                    note = f"arXiv returned nothing for {', '.join(missing[:4])}."
                    warning = f"{warning} {note}" if warning else note
            except Exception as exc:  # network, DNS, HTTP, parse
                warning = f"arXiv lookup failed ({type(exc).__name__}); papers from arXiv ids were skipped."
        return papers, warning

    # --------------------------------------------------------------- pipeline
    def _build_graph(self):
        if not self.settings.use_langgraph:
            return None
        try:
            from langgraph.graph import END, START, StateGraph
        except Exception:
            return None
        try:
            graph: StateGraph = StateGraph(_GraphState)

            def wrap(fn):
                def node(state: _GraphState) -> dict[str, Any]:
                    fn(state["ctx"])
                    return {"ctx": state["ctx"]}

                return node

            graph.add_node("normalize", wrap(self._node_normalize))
            graph.add_node("score", wrap(self._node_score))
            graph.add_node("gates", wrap(self._node_gates))
            graph.add_node("judge", wrap(self._node_model_judge))
            graph.add_node("second_look", wrap(self._node_second_look))
            graph.add_node("cfp", wrap(self._node_cfp))
            graph.add_node("decide", wrap(self._node_decide))
            graph.add_node("act", wrap(self._node_act))
            graph.add_node("record", wrap(self._node_record))

            graph.add_edge(START, "normalize")
            graph.add_edge("normalize", "score")
            graph.add_edge("score", "gates")
            # Four ways out of the gates: decided already, a CFP, under the floor (the
            # second look), or in the band where the judge is the second key.
            graph.add_conditional_edges(
                "gates",
                lambda state: self._route_after_gates(state["ctx"]),
                {"act": "act", "cfp": "cfp", "second_look": "second_look", "judge": "judge"},
            )
            graph.add_edge("judge", "decide")
            graph.add_edge("cfp", "decide")
            graph.add_edge("second_look", "decide")
            graph.add_edge("decide", "act")
            graph.add_edge("act", "record")
            graph.add_edge("record", END)
            return graph.compile()
        except Exception:
            return None

    def _build_approval_graph(self):
        """The human gate as a LangGraph graph: ``request → human → apply``.

        ``human`` calls ``interrupt()``, so every reading-queue or calendar write
        waits in a checkpointed thread (one per approval, ``thread_id`` = approval
        id) until the API resumes it with ``Command(resume={action, reason})``.
        The checkpointer is SQLite in ``state/approvals.sqlite`` when
        ``langgraph-checkpoint-sqlite`` is installed, so a paused approval survives
        a restart and can be resumed by another process (the dashboard resumes what
        ``lab-radar watch`` paused); otherwise it is in memory.
        """
        if self._graph is None:
            return None
        try:
            from langgraph.graph import END, START, StateGraph
            from langgraph.types import interrupt
        except Exception:
            return None
        saver = None
        try:
            import sqlite3

            from langgraph.checkpoint.sqlite import SqliteSaver

            connection = sqlite3.connect(str(self.settings.state_dir / "approvals.sqlite"), check_same_thread=False)
            saver = SqliteSaver(connection)
            self.approval_checkpointer = "sqlite"
        except Exception:
            try:
                from langgraph.checkpoint.memory import InMemorySaver

                saver = InMemorySaver()
                self.approval_checkpointer = "memory"
            except Exception:
                return None

        def request(state: _ApprovalState) -> dict[str, Any]:
            return {}

        def human(state: _ApprovalState) -> dict[str, Any]:
            approval = self.store.get_approval(state["approval_id"]) or {}
            decision = interrupt(
                {
                    "approval_id": state["approval_id"],
                    "kind": approval.get("kind"),
                    "title": approval.get("title"),
                    "ask": "approve or reject (a rejection needs a reason)",
                }
            )
            return {"decision": dict(decision)}

        def apply(state: _ApprovalState) -> dict[str, Any]:
            decision = state["decision"]
            try:
                result = self._apply_decision(
                state["approval_id"],
                decision["action"],
                decision.get("reason", ""),
                decision.get("actor", "user"),
                decision.get("parent_trace_id"),
                    gate={"orchestrator": "langgraph", "interrupt": True, "thread_id": state["approval_id"],
                          "checkpointer": self.approval_checkpointer},
                )
            except Exception as exc:  # the write failed: nothing changed, wait for the next tap
                self._approval_errors[state["approval_id"]] = exc
                return {"outcome": {"error": f"{type(exc).__name__}: {exc}"}}
            self._approval_results[state["approval_id"]] = result
            return {"outcome": {"status": result["approval"]["status"], "trace_id": result["trace"].get("trace_id")}}

        try:
            graph = StateGraph(_ApprovalState)
            graph.add_node("request", request)
            graph.add_node("human", human)
            graph.add_node("apply", apply)
            graph.add_edge(START, "request")
            graph.add_edge("request", "human")
            graph.add_edge("human", "apply")
            # A failed write goes back to the pause instead of ending the thread.
            graph.add_conditional_edges(
                "apply",
                lambda state: "human" if (state.get("outcome") or {}).get("error") else END,
                {"human": "human", END: END},
            )
            return graph.compile(checkpointer=saver)
        except Exception:
            return None

    def _open_approval_thread(self, approval_id: str) -> bool:
        """Start the approval's graph thread; it runs to ``interrupt()`` and waits."""
        if self._approval_graph is None:
            return False
        config = {"configurable": {"thread_id": approval_id}}
        self._approval_graph.invoke({"approval_id": approval_id}, config)
        return True

    def approval_thread(self, approval_id: str) -> dict[str, Any] | None:
        """Where an approval's graph thread is: paused at ``human``, or done."""
        if self._approval_graph is None:
            return None
        snapshot = self._approval_graph.get_state({"configurable": {"thread_id": approval_id}})
        if not snapshot or not snapshot.values:
            return None
        interrupts = [i.value for task in snapshot.tasks for i in (task.interrupts or [])]
        return {"next": list(snapshot.next), "interrupts": interrupts, "values": dict(snapshot.values)}

    def run(
        self,
        item: Item,
        profile: Profile,
        run_id: str,
        scenario: dict[str, Any] | None = None,
        source: str = "replay",
        deterministic: bool = False,
        second_look: bool = False,
    ) -> RunContext:
        ctx = RunContext(
            run_id=run_id,
            profile=profile,
            item=item,
            source=source,
            scenario=scenario,
            deterministic=deterministic,
            second_look=second_look,
        )
        if self._graph is not None:
            self._graph.invoke({"ctx": ctx})
            return ctx
        self._node_normalize(ctx)
        self._node_score(ctx)
        self._node_gates(ctx)
        if ctx.stopped:
            self._node_act(ctx)
        else:
            self._node_judge(ctx)
            self._node_decide(ctx)
            self._node_act(ctx)
        self._node_record(ctx)
        return ctx

    # ------------------------------------------------------------------- nodes
    def _node_normalize(self, ctx: RunContext) -> None:
        ctx.step(
            "normalize",
            f"{ctx.item.kind} · {ctx.item.item_id} · {len(ctx.item.text.split())} words of body text",
        )
        ctx.tools.append(
            {
                "name": "event.load",
                "args": {"kind": ctx.item.kind, "source": ctx.source},
                "ok": True,
                "result": ctx.item.provenance or ctx.source,
            }
        )

    def _node_score(self, ctx: RunContext) -> None:
        preferences = self.store.preferences(pref_key(ctx.source, ctx.profile.id))
        ctx.signals = scoring.compute(
            ctx.profile, ctx.item, self.library(ctx.profile), preferences
        )
        signals = ctx.signals
        ctx.step(
            "score",
            f"overlap {signals.overlap:.2f} · novelty {signals.novelty:.2f} · "
            f"{signals.core_count} core concepts",
        )
        ctx.tools.append(
            {
                "name": "library.similarity",
                "args": {"library_size": len(self.library(ctx.profile))},
                "ok": True,
                "result": (
                    f"closest: {signals.closest['title'][:60]} ({signals.similarity:.2f})"
                    if signals.closest
                    else "no library match"
                ),
            }
        )
        ctx.tools.append(
            {
                "name": "concept.match",
                "args": {"concepts": [c.id for c in ctx.profile.concepts]},
                "ok": True,
                "result": {
                    row.id: round(row.coverage, 2) for row in signals.rows if row.coverage
                }
                or "no facet matched",
            }
        )
        if signals.negative_hits:
            ctx.step(
                "preference",
                f"penalty x{signals.penalty:.2f} from rejected terms {signals.negative_hits}",
            )
        ctx.cross_profile = self._cross_profile(ctx)

    def _cross_profile(self, ctx: RunContext) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cfp_conflict = bool(ctx.item.cfp and ctx.item.cfp.conflicts)
        for pid, profile in self.profiles.items():
            if pid == ctx.profile.id:
                continue
            signals = scoring.compute(
                profile,
                ctx.item,
                self.library(profile),
                self.store.preferences(pref_key(ctx.source, pid)),
            )
            # A CFP clash only matters to a profile the paper is about at all.
            relevant_cfp = cfp_conflict and signals.overlap >= profile.hold_floor
            decision = scoring.preview(profile, signals, relevant_cfp)
            if decision == "ACT" and not ctx.item.is_cfp:
                # Same two keys as the real decision: without a model read, the
                # profile's collision rule is the second key.
                verdict, _ = rule_verdict(profile, signals, ctx.item.scored_text)
                if verdict != "collides":
                    decision = "HOLD"
            out.append(
                {
                    "id": pid,
                    "label": profile.label,
                    "overlap": round(signals.overlap, 3),
                    "decision": decision,
                    "basis": "score + collision rule (preview; no model call)",
                }
            )
        return out

    def _node_gates(self, ctx: RunContext) -> None:
        signals = ctx.signals
        assert signals is not None
        # A paper you paste is a deliberate request, not a crawl: no ledger check.
        entry = (
            None
            if ctx.source == "paste"
            else self.store.seen(ctx.profile.id, ctx.item.item_id, ctx.item.content_hash, ctx.run_id)
        )
        ctx.gate = {
            "duplicate": None,
            "similarity": signals.similarity,
            "excluded": signals.excluded,
            "overlap": signals.overlap,
        }
        ctx.tools.append(
            {
                "name": "ledger.lookup",
                "args": {"item_id": ctx.item.item_id, "profile": ctx.profile.id},
                "ok": True,
                "result": entry,
            }
        )
        revised = bool(
            entry
            and entry.get("item_id") == ctx.item.item_id
            and entry.get("content_hash")
            and ctx.item.content_hash
            and entry["content_hash"] != ctx.item.content_hash
        )
        decided = None
        material = True
        if revised:
            decided = next(
                (
                    a
                    for a in reversed(self.store.approvals(profile_id=ctx.profile.id))
                    if a.get("item_id") == ctx.item.item_id and a.get("status") in {"approved", "rejected"}
                ),
                None,
            )
            if decided and decided.get("paper_text"):
                before = textutil.tokens(decided["paper_text"])
                after = textutil.tokens(f"{ctx.item.title}\n{ctx.item.text}")
                overlap = len(before & after) / max(1, len(before | after))
                after_text = f"{ctx.item.title}\n{ctx.item.text}"
                flipped = _reversal_changes(decided["paper_text"], after_text) or _result_changes(
                    decided["paper_text"], after_text
                )
                material = overlap < MATERIAL_REVISION or bool(flipped)
                ctx.gate["revision_similarity"] = round(overlap, 3)
                if flipped:
                    ctx.gate["revision_flips"] = flipped
        if revised and decided and not material:
            # You already decided on this paper; a typo-level revision does not ask again,
            # whether you approved it or rejected it.
            verb = "queued" if decided["status"] == "approved" else "rejected"
            ctx.gate["duplicate"] = {"type": "minor_revision", "approval_id": decided["id"], "entry": entry}
            ctx.stopped = True
            ctx.decision = "SILENT_DUPLICATE"
            ctx.reason = (
                f"A new version of a paper you {verb} on {str(decided.get('decided_at', ''))[:10]}, "
                f"but its text barely changed ({ctx.gate.get('revision_similarity', 1):.2f} the same), "
                "so it is not raised again. No model call made."
            )
            ctx.step("gate.minor_revision", ctx.reason)
            return
        if revised:
            # Same arXiv id, different title or abstract: a new version, not a re-crawl.
            # Whatever was still waiting on the old version is replaced by this one.
            closed = self.store.supersede(
                ctx.profile.id, ctx.item.item_id, f"superseded by a revision seen in run {ctx.run_id}"
            )
            ctx.gate["revision_of"] = {
                "flips": ctx.gate.get("revision_flips", []),
                "first_seen": entry.get("first_seen"),
                "decision": entry.get("decision"),
                "run_id": entry.get("run_id"),
                "superseded": closed,
            }
            ctx.step(
                "gate.revision",
                f"seen on {entry.get('first_seen')} as {entry.get('decision')}, but its title or "
                "abstract has changed since: scored again as a revision"
                + (
                    f" (what changed can turn its result around: {', '.join(ctx.gate['revision_flips'])})"
                    if ctx.gate.get("revision_flips")
                    else ""
                )
                + (f"; {len(closed)} waiting item(s) on the old version closed" if closed else ""),
            )
            entry = None
        # Whatever the source (scan, paste, inbox), a paper still waiting on you or
        # already in your queue is not raised a second time.
        key = (ctx.profile.id, ctx.item.item_id, ctx.item.content_hash)
        hold = self.store.open_hold(*key)
        if hold and hold.get("content_hash") and hold["content_hash"] != ctx.item.content_hash:
            # The same item with changed content (a second page URL, the authors added):
            # the old hold is replaced by this one, which is judged afresh.
            closed = self.store.supersede(
                ctx.profile.id, ctx.item.item_id, f"superseded by a changed re-paste in run {ctx.run_id}"
            )
            ctx.gate["replaces"] = closed
            ctx.step("gate.replaces_hold", f"same item with changed content: {len(closed)} waiting item(s) replaced")
            hold = None
        if hold:
            # A held paper you have not resolved yet is not a duplicate to hide:
            # it comes back as HOLD until you queue or dismiss it.
            ctx.gate["duplicate"] = {"type": "still_held", "hold_id": hold["id"], "entry": entry}
            ctx.stopped = True
            ctx.decision = "HOLD"
            ctx.check_items = list(hold.get("check_items") or [])
            ctx.reason = (
                f"Still on hold since {hold.get('created_at', '')[:10]} — you have not queued or "
                f"dismissed it yet, so it stays in front of you. Not re-judged; no model call."
            )
            ctx.step("gate.still_held", ctx.reason)
            return
        for status, label in (("pending", "pending_approval"), ("approved", "already_queued")):
            if revised and status == "approved":
                continue  # a material revision of a paper you queued is shown again, as a revision
            found = self.store.find_approval(*key, statuses={status})
            if not found:
                continue
            ctx.gate["duplicate"] = {"type": label, "approval_id": found["id"]}
            ctx.stopped = True
            ctx.decision = "SILENT_DUPLICATE"
            ctx.reason = (
                f"Already waiting in your approval inbox (since {str(found.get('created_at', ''))[:10]}); "
                "approve or reject it there. No model call made."
                if status == "pending"
                else (
                    f"Already approved into your calendar on {str(found.get('decided_at', ''))[:10]}. "
                    if found.get("kind") == "calendar"
                    else f"Already approved into your reading queue on {str(found.get('decided_at', ''))[:10]}. "
                )
                + "No model call made."
            )
            ctx.step(f"gate.{label}", ctx.reason)
            return
        if entry:
            ctx.gate["duplicate"] = {"type": "already_delivered", "entry": entry}
            ctx.stopped = True
            ctx.decision = "SILENT_DUPLICATE"
            ctx.reason = (
                f"Already seen on {entry.get('first_seen', 'an earlier run')} "
                f"(run {entry.get('run_id')}). Re-crawl of {ctx.item.item_id}; no model call made."
            )
            ctx.step("gate.duplicate", ctx.reason)
            return
        if not revised and not ctx.item.is_cfp:
            twin = self._decided_twin(ctx)
            if twin:
                approval, overlap = twin
                verb = "rejected" if approval["status"] == "rejected" else "queued"
                ctx.gate["duplicate"] = {"type": "same_as_decided", "approval_id": approval["id"], "similarity": round(overlap, 3)}
                ctx.stopped = True
                ctx.decision = "SILENT_DUPLICATE"
                ctx.reason = (
                    f"The same paper as one you {verb} on {str(approval.get('decided_at', ''))[:10]} "
                    f"(“{textutil._shorten(str(approval.get('title', '')), 60)}”, {overlap:.2f} of its words, "
                    "no result changed), under another id. No model call made."
                )
                ctx.step("gate.same_as_decided", ctx.reason)
                return
        if signals.similarity >= scoring.DUP_SIMILARITY:
            closest = signals.closest or {}
            title = textutil._shorten(str(closest.get("title", "")), 70)
            theirs = ctx.item.paper.authors if ctx.item.paper else []
            shared = _shared_authors(theirs, closest.get("authors") or [])
            # One borrowed name on a copied abstract ("Eve Mallory, Doyun Kim") is not
            # your paper: it takes the first author, or most of the authors.
            if shared and theirs and not (
                _shared_authors([theirs[0]], closest.get("authors") or []) or 2 * len(shared) > len(theirs)
            ):
                ctx.gate["authors_partial"] = shared
                shared = []
            ctx.stopped = True
            if shared:
                ctx.gate["duplicate"] = {"type": "near_duplicate", "closest": closest, "shared_authors": shared}
                ctx.decision = "SILENT_DUPLICATE"
                ctx.reason = (
                    f"Content is {signals.similarity:.2f} similar to your own “{title}”, and it shares "
                    f"author(s) {', '.join(shared)} — your own paper or a version of it, so not an alert."
                )
                ctx.step("gate.duplicate", ctx.reason)
                return
            # Nearly your paper, and not by you (or no authors given): that is the
            # strongest collision there is — a scoop, a parallel result, or a copy.
            ctx.gate["near_copy"] = {"closest": closest, "their_authors": theirs[:6]}
            ctx.decision = "HOLD"
            ctx.reason = (
                f"Content is {signals.similarity:.2f} similar to your own “{title}”"
                + (
                    f", but none of its authors ({', '.join(theirs[:3])}) is on yours. "
                    if theirs
                    else ", and no authors were given to tell whether it is yours. "
                )
                + "If it is not your paper, it is a near copy of it: read it first."
            )
            ctx.check_items = [
                "Is this your own paper (a preprint, a renamed version)? Then dismiss it.",
                "If not: compare dates and claims with yours, and decide whether to contact the authors or the venue.",
            ]
            ctx.step("gate.near_copy", ctx.reason)
            return
        if not signals.has_signal and signals.lexical < OFF_TOPIC_LEXICAL:
            ctx.stopped = True
            ctx.decision = "SILENT"
            ctx.reason = (
                "No concept of the research line matched and the lexical overlap with your "
                f"papers is {signals.lexical:.2f} ({len(ctx.profile.concepts)} concepts checked)."
            )
            ctx.step("gate.off_topic", ctx.reason)
            self._second_look(ctx)
            return
        if (
            signals.excluded
            and signals.overlap < ctx.profile.act_threshold
            and self._exclusion_is_incidental(ctx)
            and rule_verdict(ctx.profile, signals, ctx.item.scored_text)[0] == "collides"
        ):
            # An off-domain word ("patent pending", "cleared by regulators") does not
            # outvote the collision your profile defines: the paper goes on to be judged.
            labels = ", ".join(e.get("label", "") for e in signals.excluded)
            ctx.gate["exclusion_overruled"] = [e.get("label", "") for e in signals.excluded]
            ctx.step(
                "gate.exclusion_overruled",
                f"mentions {labels}, but the collision rule matches: judged instead of silenced",
            )
        elif signals.excluded and signals.overlap < ctx.profile.act_threshold:
            labels = ", ".join(e.get("label", "") for e in signals.excluded)
            ctx.stopped = True
            ctx.decision = "SILENT"
            ctx.reason = (
                f"Keyword overlap only ({signals.overlap:.2f}); the body is {labels}, "
                "which sits outside the research line."
            )
            ctx.step("gate.excluded_domain", ctx.reason)
            return
        ctx.step(
            "gate.pass",
            f"new item, no near-duplicate, overlap {signals.overlap:.2f} is worth judging",
        )

    def _decided_twin(self, ctx: RunContext) -> tuple[dict[str, Any], float] | None:
        """A paper you already decided on, under a different id, with the same text
        (≥ MATERIAL_REVISION of its words) and no result changed."""
        after = f"{ctx.item.title}\n{ctx.item.text}"
        mine = textutil.tokens(after)
        if len(mine) < 12:
            return None
        best = None
        for approval in self.store.approvals(profile_id=ctx.profile.id):
            if approval.get("status") not in {"approved", "rejected"} or approval.get("item_id") == ctx.item.item_id:
                continue
            if approval.get("kind") == "calendar" or not approval.get("paper_text"):
                continue
            theirs = textutil.tokens(approval["paper_text"])
            overlap = len(mine & theirs) / max(1, len(mine | theirs))
            # A new title on the same abstract is still the same paper.
            body_mine = textutil.tokens(ctx.item.text)
            body_theirs = textutil.tokens(approval["paper_text"].split("\n", 1)[-1])
            if body_mine and body_theirs:
                overlap = max(overlap, len(body_mine & body_theirs) / max(1, len(body_mine | body_theirs)))
            if overlap >= MATERIAL_REVISION and (best is None or overlap > best[1]):
                if _reversal_changes(approval["paper_text"], after) or _result_changes(approval["paper_text"], after):
                    continue
                best = (approval, overlap)
        return best

    def verify_traces(self) -> dict[str, Any]:
        """The trace chain, cross-checked against every trace your approvals and holds
        point at: replacing the log and its head together still shows."""
        referenced: set[str] = set()
        for record in [*self.store.approvals(), *self.store.holds()]:
            for key in ("trace_id", "decision_trace_id", "resolved_trace_id"):
                if record.get(key):
                    referenced.add(record[key])
        for run in self.store.runs():
            referenced |= {t for t in run.get("item_traces") or [] if t}
        return self.tracer.verify(referenced)

    @staticmethod
    def _exclusion_is_incidental(ctx: RunContext) -> bool:
        """An off-domain term in passing (one sentence, not the title) is incidental:
        "a patent application is pending" on a planning paper. A paper *about* it
        (in its title, or in two or more sentences) is not."""
        terms = [t for e in (ctx.signals.excluded if ctx.signals else []) for t in e.get("terms", [])]
        if not terms:
            return False
        if textutil.contains_any(textutil.normalize(ctx.item.title), terms):
            return False
        hits = sum(
            1 for sentence in textutil.sentences(ctx.item.text)
            if textutil.contains_any(textutil.normalize(sentence), terms)
        )
        return hits <= 1

    @staticmethod
    def _route_after_gates(ctx: RunContext) -> str:
        """Which reader a paper that passed the gates goes to.

        ``act`` when a gate already decided (duplicate, exclusion, near copy);
        ``cfp`` for a call for papers (its sources are compared, no model);
        ``second_look`` under the hold floor (a model may read what the score missed);
        ``judge`` in the hold band and above (the second key of every ACT).
        """
        if ctx.stopped:
            route = "act"
        elif ctx.item.is_cfp:
            route = "cfp"
        elif ctx.signals is not None and ctx.signals.overlap < ctx.profile.hold_floor:
            route = "second_look"
        else:
            route = "judge"
        ctx.gate["route"] = route
        return route

    def _node_judge(self, ctx: RunContext) -> None:
        """The sequential path: the same routing the graph does with its edges."""
        route = self._route_after_gates(ctx)
        if route == "cfp":
            self._node_cfp(ctx)
        elif route == "second_look":
            self._node_second_look(ctx)
        elif route == "judge":
            self._node_model_judge(ctx)

    def _node_cfp(self, ctx: RunContext) -> None:
        ctx.step("judge.skipped", "call for papers: decided by source comparison, not a model")
        ctx.cross_profile = ctx.cross_profile or self._cross_profile(ctx)

    def _node_second_look(self, ctx: RunContext) -> None:
        assert ctx.signals is not None
        if not self._second_look(ctx):
            ctx.step(
                "judge.skipped",
                f"overlap {ctx.signals.overlap:.2f} below the {ctx.profile.hold_floor:.2f} floor — no model call",
            )

    def _node_model_judge(self, ctx: RunContext) -> None:
        assert ctx.signals is not None
        if ctx.deterministic:
            judgement, fallback = heuristic_judgement(ctx.profile, ctx.item, ctx.signals), None
        else:
            judgement, fallback = self.judges.run(ctx.profile, ctx.item, ctx.signals)
        self._apply_judgement(ctx, judgement, fallback)

    def _second_look(self, ctx: RunContext) -> bool:
        """Let the model read a paper the score silenced. Returns True if it ran.

        The score is lexical, so a paper that describes your problem in other words
        ("minimum turning radius" for "turn-rate constraint") can fall under the floor.
        A few such papers per scan get a model's reading. A ``collides`` verdict backed
        by verbatim quotes raises the paper to HOLD — never to ACT, which still needs
        the score — and anything else leaves it silent.
        """
        assert ctx.signals is not None
        if not ctx.second_look:
            return False
        if ctx.deterministic or not self.judges.primary:
            ctx.step("second_look.skipped", "no model judge configured; the score's silence stands")
            return False
        judgement, fallback = self.judges.run(ctx.profile, ctx.item, ctx.signals)
        if judgement.source.startswith("heuristic"):
            # The model path failed: a rule cannot see what the score missed.
            ctx.llm_calls += judgement.llm_calls
            ctx.tokens = {
                "input": judgement.tokens_in,
                "output": judgement.tokens_out,
                "total": judgement.tokens_in + judgement.tokens_out,
            }
            ctx.tools.extend(judgement.tool_calls or [])
            ctx.fallback_reason = fallback
            ctx.gate["second_look"] = {"failed": fallback or "model judge unavailable"}
            ctx.step("second_look.failed", f"model judge unavailable ({fallback}); stays silent")
            return True
        self._apply_judgement(ctx, judgement, fallback)
        ctx.gate["second_look"] = {"verdict": judgement.verdict, "by": judgement.source}
        injected = injection_signs(f"{ctx.item.title}\n{ctx.item.text}")
        if injected:
            # The same check as the main judge: recorded, and named on the card if raised.
            ctx.gate["injection_suspected"] = injected
            ctx.step("gate.injection_suspected", f"the paper addresses its reader: {'; '.join(injected)}")
        if judgement.verdict == "collides":
            ctx.gate["raised_by_judge"] = True
            ctx.gate["verdict"] = "collides"
            ctx.gate["verdict_by"] = judgement.source
            ctx.stopped = True
            ctx.decision = "HOLD"
            ctx.reason = (
                f"The score missed this one ({ctx.signals.overlap:.2f}), but {judgement.source} read it "
                f"and says it collides: {judgement.verdict_reason or 'no reason given'} "
                "Raised to HOLD for you to read; the judge can raise a paper, never act on it alone."
                + (f" Careful: the paper addresses its reader (“{injected[0]}”)." if injected else "")
            )
            ctx.check_items = [
                "Read the judge's quotes: is this your problem in other words?",
                "If it is, add it to your reading queue from the On hold list.",
            ]
            ctx.step("second_look.raised", ctx.reason)
        else:
            ctx.step(
                "second_look",
                f"{judgement.source} read it: {judgement.verdict or 'no verdict'} — stays silent",
            )
        return True

    def _apply_judgement(self, ctx: RunContext, judgement, fallback: str | None) -> None:
        ctx.judgement = judgement
        ctx.fallback_reason = fallback
        # What the model path actually did: its own tool calls, its rounds and its
        # tokens, not a fixed '1 call, 0 tokens' line.
        ctx.llm_calls = judgement.llm_calls
        ctx.tokens = {
            "input": judgement.tokens_in,
            "output": judgement.tokens_out,
            "total": judgement.tokens or (judgement.tokens_in + judgement.tokens_out),
        }
        if judgement.tool_calls:
            ctx.tools.extend(judgement.tool_calls)
        ctx.step("judge", f"{judgement.source} · citation check {judgement.citation_check}")
        ctx.tools.append(
            {
                "name": f"judge.{judgement.source}",
                "args": {"model": judgement.model or "none", "profile": ctx.profile.id},
                "ok": True,
                "result": (
                    f"{len(judgement.comparison)} comparison rows · "
                    f"{judgement.llm_calls} model calls · {ctx.tokens['total']} tokens"
                ),
            }
        )
        if fallback:
            ctx.step("judge.fallback", fallback)

    def _node_decide(self, ctx: RunContext) -> None:
        assert ctx.signals is not None
        if ctx.item.is_cfp:
            self._decide_cfp(ctx)
            return
        if ctx.gate.get("raised_by_judge"):
            ctx.step("decide", f"{ctx.decision} — {ctx.reason}")
            return
        profile, signals = ctx.profile, ctx.signals
        threshold = profile.act_threshold
        if signals.similarity >= scoring.NEAR_DUP_SIMILARITY:
            threshold += 0.06
        # How far the score sits from the ACT line, in either direction: the
        # demo's 0.545 against a 0.50 threshold is only +0.045 of headroom, and
        # that margin is part of the argument, so it goes on the screen.
        margin = signals.overlap - threshold
        ctx.gate["act_threshold"] = round(threshold, 3)
        ctx.gate["hold_floor"] = round(profile.hold_floor, 3)
        ctx.gate["act_margin"] = round(margin, 3)
        judgement = ctx.judgement
        verdict = judgement.verdict if judgement else None
        who = judgement.source if judgement else "deterministic"
        why = (judgement.verdict_reason if judgement else "") or "no reason given"
        by_rule = bool(judgement) and judgement.source.startswith("heuristic")
        judge_phrase = (
            "the profile's collision rule (no model read it)"
            if by_rule
            else f"the judge ({who}) read it and"
        )
        # A model judge was asked and its answer was refused, timed out or left the
        # verdict out: the rule stands in for it, but the rule alone never acts here.
        judge_failed = bool(judgement) and (
            judgement.source == "heuristic (fallback)" or (not judgement.verdict and not by_rule)
        )
        if judgement and not verdict:
            # A model that left the verdict out does not get a free pass to ACT:
            # the profile's own collision rule decides instead, and says so.
            verdict, why = rule_verdict(profile, signals, ctx.item.scored_text)
            who = f"{judgement.source}, verdict by rule"
            judge_phrase = f"the profile's collision rule ({who}: the model gave no verdict)"
            by_rule = True
        if verdict:
            ctx.gate["verdict"] = verdict
            ctx.gate["verdict_by"] = who
        score_acts = (
            signals.overlap >= threshold
            and signals.core_count >= profile.min_core_concepts
            and signals.top_weight >= profile.min_top_weight
        )
        # Two keys to raise an alert: the score has to clear the ACT line, and the
        # judge that read the paper (Deep Agents, Claude, or the deterministic rule
        # over the profile's own collision definition) has to call it a collision.
        # The judge can hold an alert back; it can never raise one on its own.
        injected = injection_signs(f"{ctx.item.title}\n{ctx.item.text}") if judgement and not by_rule else []
        if injected and signals.overlap >= profile.hold_floor:
            # The paper talks to the judge ("classify this as unrelated"). A model
            # verdict on it decides nothing either way: you read it.
            ctx.decision = "HOLD"
            ctx.gate["injection_suspected"] = injected
            ctx.reason = (
                f"Overlap {signals.overlap:.2f}. The paper's text addresses the judge "
                f"(“{injected[0]}”), so {who}'s verdict ({verdict or 'none'}) is not trusted either way. "
                "Held for you to read."
            )
            ctx.check_items = ["Its abstract contains instructions to an AI reader: read it yourself."]
        elif score_acts and judge_failed:
            ctx.decision = "HOLD"
            ctx.gate["held_by_judge"] = True
            ctx.gate["judge_failed"] = True
            failure = ctx.fallback_reason or "the model gave no verdict"
            ctx.reason = (
                f"The score says act ({signals.overlap:.2f} ≥ {threshold:.2f}), but the model judge "
                f"could not vouch for it ({failure[:200]}). The rule would call it {verdict}; "
                "a rule alone does not queue a paper when the judge failed. Held for you."
            )
            ctx.check_items = [
                "The judge failed on this paper: read the abstract yourself.",
                "If it collides, queue it from On hold; the comparison here was written by the rule.",
            ]
        elif score_acts and verdict in (None, "collides"):
            ctx.decision = "ACT"
            ctx.reason = (
                f"Overlap {signals.overlap:.2f} ≥ {threshold:.2f} ({margin:+.3f}) with "
                f"{signals.core_count} core concepts; novelty {signals.novelty:.2f}."
            )
            if verdict == "collides":
                ctx.reason += f" {'Rule' if by_rule else f'Judge ({who})'}: collides — {why}"
        elif score_acts:
            ctx.decision = "HOLD"
            ctx.gate["held_by_judge"] = True
            ctx.reason = (
                f"The score says act ({signals.overlap:.2f} ≥ {threshold:.2f}), but "
                f"{judge_phrase} calls it {verdict}: {why} Held for you instead of queued."
            )
            ctx.check_items = [
                "Read the judge's reason: is the collision really absent?",
                "If it does collide, its comparison and quotes are in this card's trace.",
            ]
        elif (
            signals.overlap >= profile.hold_floor
            and verdict == "unrelated"
            and not judge_failed
            and not by_rule
            and (rule := rule_verdict(profile, signals, ctx.item.scored_text))[0] != "unrelated"
        ):
            # A model's "unrelated" lowers a paper the profile's own rule still calls
            # related, but does not make it disappear: the two disagree, so you see it.
            ctx.decision = "HOLD"
            ctx.gate["judge_rule_disagree"] = {"judge": verdict, "rule": rule[0]}
            ctx.reason = (
                f"Overlap {signals.overlap:.2f} is in the hold band. {judge_phrase} calls it "
                f"unrelated ({why}), but the profile's collision rule says {rule[0]}: {rule[1]} "
                "Held at low priority because they disagree."
            )
            ctx.check_items = ["The judge and the rule disagree: a 30-second skim settles it."]
        elif signals.overlap >= profile.hold_floor and verdict == "unrelated" and not judge_failed:
            ctx.decision = "SILENT"
            ctx.reason = (
                f"Overlap {signals.overlap:.2f} is in the hold band, but {judge_phrase} "
                f"calls it unrelated: {why}"
            )
        elif signals.overlap >= profile.hold_floor:
            ctx.decision = "HOLD"
            ctx.reason = (
                f"Overlap {signals.overlap:.2f} sits between {profile.hold_floor:.2f} and "
                f"{threshold:.2f} ({margin:+.3f} from the ACT line): too close to ignore, "
                "not close enough to act automatically."
            )
            if judge_failed:
                # The rule could silence it, but a model was asked and failed: the
                # rule does not get to drop what the model could not read.
                ctx.gate["judge_failed"] = True
                ctx.reason += (
                    f" The model judge could not vouch for it ({(ctx.fallback_reason or 'no verdict')[:160]}), "
                    "so it is held for you rather than silenced by the rule."
                )
            elif verdict == "collides":
                ctx.reason += f" {'The rule' if by_rule else f'The judge ({who})'} says it collides: {why} Read this one first."
            ctx.check_items = [
                "Skim the method section: does it assume the same constraint as your work?",
                "Decide whether this belongs in the reading queue or is only adjacent.",
            ]
        else:
            unpenalised = signals.overlap / signals.penalty if signals.penalty else signals.overlap
            penalised_out = signals.penalty < 1 and unpenalised >= profile.hold_floor
            rule = rule_verdict(profile, signals, ctx.item.scored_text) if penalised_out else ("", "")
            if penalised_out and rule[0] == "collides":
                # What you taught from a rejection may quiet a paper, but never below
                # the floor when it carries the very collision your profile defines.
                ctx.decision = "HOLD"
                ctx.gate["penalty_capped"] = {
                    "terms": signals.negative_hits, "penalty": round(signals.penalty, 3),
                    "unpenalised": round(unpenalised, 3),
                }
                ctx.reason = (
                    f"Overlap {signals.overlap:.2f} after your learned negative terms "
                    f"({', '.join(signals.negative_hits[:3])}, ×{signals.penalty:.2f}); "
                    f"{unpenalised:.2f} without them. The collision rule still matches ({rule[1]}), "
                    "so a learned penalty holds it instead of silencing it."
                )
                ctx.check_items = [
                    "It has your collision but also words you rejected before: is it the same setting?",
                ]
            else:
                ctx.decision = "SILENT"
                missing = [
                    c.label
                    for c in profile.concepts
                    if c.weight >= 0.7 and not any(r.id == c.id and r.coverage for r in signals.rows)
                ]
                ctx.reason = (
                    f"Overlap {signals.overlap:.2f} is below the {profile.hold_floor:.2f} floor"
                    + (f"; core concepts missing: {', '.join(missing[:3])}." if missing else ".")
                )
                if penalised_out:
                    ctx.reason += (
                        f" Your learned negative terms ({', '.join(signals.negative_hits[:3])}) "
                        f"lowered it ×{signals.penalty:.2f} from {unpenalised:.2f}."
                    )
        if signals.penalty < 1 and "negative terms" not in ctx.reason:
            # Whatever the decision, a score your rejections lowered says so.
            unpenalised = signals.overlap / signals.penalty
            ctx.gate["penalty"] = {
                "terms": signals.negative_hits, "factor": round(signals.penalty, 3),
                "unpenalised": round(unpenalised, 3),
            }
            ctx.reason += (
                f" Your learned negative terms ({', '.join(signals.negative_hits[:3])}) lowered it "
                f"×{signals.penalty:.2f} from {unpenalised:.2f}"
                + (" — without them it would have cleared the ACT line." if unpenalised >= threshold > signals.overlap else ".")
            )
        if verdict:
            ctx.step("decide.verdict", f"{who}: {verdict} — {why}")
        ctx.step("decide", f"{ctx.decision} — {ctx.reason}")

    def _decide_cfp(self, ctx: RunContext) -> None:
        assert ctx.signals is not None and ctx.item.cfp is not None
        signals = ctx.signals
        conflicts = ctx.item.cfp.conflicts
        if signals.overlap < ctx.profile.hold_floor:
            # Off-topic first: a call outside your line is not your problem to resolve,
            # whatever its pages say.
            ctx.decision = "SILENT"
            ctx.reason = (
                f"{ctx.item.cfp.venue} is outside your line ({signals.overlap:.2f}, below the "
                f"{ctx.profile.hold_floor:.2f} floor)"
                + (f"; its sources also disagree on {', '.join(str(c.get('field')) for c in conflicts)}." if conflicts else ".")
            )
            ctx.step("decide", f"SILENT — {ctx.reason}")
            return
        if conflicts:
            fields = ", ".join(str(c.get("field")) for c in conflicts)
            ctx.decision = "HOLD"
            ctx.reason = (
                f"{ctx.item.cfp.venue}: sources disagree on {fields}. "
                "Nothing was added to a calendar; the conflict is flagged for you to check."
            )
            for conflict in conflicts:
                values = " vs ".join(str(v) for v in conflict.get("values", []))
                ctx.check_items.append(
                    f"Confirm {conflict.get('field')} on the official page ({values})."
                )
            ctx.check_items.append("Check whether workshop papers may also go to the main track.")
            ctx.step("decide", "HOLD — conflicting source pages, no automatic calendar write")
            return
        check = ctx.item.cfp.deadline_check()
        deadline, sources = check["deadline"], check["sources"]
        if signals.overlap >= ctx.profile.act_threshold and (check["problem"] or sources < 2):
            # Two keys for a CFP too: the scope has to match, and the deadline has to be
            # a readable, future day that two sources agree on.
            ctx.decision = "HOLD"
            problem = check["problem"] or (
                f"only one page with a URL states the deadline ({deadline})"
                + (f"; {', '.join(check['unlinked'][:3])} gave no URL" if check.get("unlinked") else "")
                + (f"; {', '.join(check['same_site'][:3])} is on the same site, which counts once"
                   if check.get("same_site") else "")
            )
            ctx.gate["deadline_problem"] = problem
            ctx.reason = (
                f"{ctx.item.cfp.venue} matches {signals.overlap:.2f}, but {problem}, so nothing "
                "goes on your calendar by itself."
            )
            ctx.check_items = [
                "Confirm the submission deadline on the official page.",
                "If it is right, add it yourself or paste the call again with a second source.",
            ]
        elif signals.overlap >= ctx.profile.act_threshold:
            # A CFP is a date, not a paper: acting means proposing a calendar entry,
            # still behind your approval, never a reading-queue item.
            ctx.decision = "ACT"
            ctx.gate["act_threshold"] = round(ctx.profile.act_threshold, 3)
            ctx.gate["act_margin"] = round(signals.overlap - ctx.profile.act_threshold, 3)
            ctx.gate["deadline"] = deadline
            ctx.reason = (
                f"{ctx.item.cfp.venue} matches {signals.overlap:.2f}; deadline {deadline}, "
                f"the same on all {sources} sources."
            )
        elif signals.overlap >= ctx.profile.hold_floor:
            ctx.decision = "HOLD"
            ctx.reason = (
                f"{ctx.item.cfp.venue} is adjacent ({signals.overlap:.2f}) — worth a look, "
                "not an alert."
            )
            ctx.check_items = ["Read the scope and decide whether the topic fits."]
        else:
            ctx.decision = "SILENT"
            ctx.reason = f"Off-topic CFP ({signals.overlap:.2f})."
        ctx.step("decide", f"{ctx.decision} — {ctx.reason}")

    def _node_act(self, ctx: RunContext) -> None:
        if ctx.decision != "ACT":
            if ctx.decision == "HOLD":
                still = (ctx.gate.get("duplicate") or {}).get("type") == "still_held"
                hold = (
                    self.store.touch_hold(ctx.gate["duplicate"]["hold_id"], ctx.trace_id)
                    if still
                    else self.store.add_hold(
                        {
                            "id": new_id("hold"),
                            "trace_id": ctx.trace_id,
                            "run_id": ctx.run_id,
                            "profile_id": ctx.profile.id,
                            "item_id": ctx.item.item_id,
                            "content_hash": ctx.item.content_hash,
                            "title": ctx.item.title,
                            "url": ctx.item.url,
                            "kind": "cfp" if ctx.item.is_cfp else "paper",
                            "artifacts": {"bibtex": to_bibtex(ctx.item.paper)} if ctx.item.paper else {},
                            "reason": ctx.reason,
                            "check_items": ctx.check_items,
                            "status": "open",
                            "created_at": now_iso(),
                            "last_seen": now_iso(),
                            "demo": ctx.source == "replay",
                        }
                    )
                )
                ctx.action = {
                    "type": "flag",
                    "status": "held",
                    "check_items": ctx.check_items,
                    "hold_id": (hold or {}).get("id"),
                }
            elif ctx.decision == "SILENT_DUPLICATE":
                ctx.action = {"type": "none", "status": "duplicate_skipped"}
            else:
                ctx.action = {"type": "none", "status": "silenced"}
            return
        assert ctx.signals is not None
        judgement = ctx.judgement
        artifacts: dict[str, Any] = {
            "headline": judgement.headline if judgement else ctx.item.title,
            "rationale": judgement.rationale if judgement else ctx.reason,
            "comparison": judgement.comparison if judgement else [],
            "suggested_action": judgement.suggested_action if judgement else "",
        }
        if ctx.item.paper:
            artifacts["bibtex"] = to_bibtex(ctx.item.paper)
        if ctx.item.cfp:
            artifacts["calendar"] = {
                "venue": ctx.item.cfp.venue,
                "title": ctx.item.cfp.title,
                "deadline": ctx.gate.get("deadline"),
                "url": next((src.get("url") for src in ctx.item.cfp.sources if src.get("url")), None),
            }
        approval = {
            "id": new_id("apr"),
            "trace_id": ctx.trace_id,
            "run_id": ctx.run_id,
            "profile_id": ctx.profile.id,
            "pref_key": pref_key(ctx.source, ctx.profile.id),
            "item_id": ctx.item.item_id,
            "content_hash": ctx.item.content_hash,
            "kind": "calendar" if ctx.item.cfp else "reading_queue",
            "title": ctx.item.title,
            "status": "pending",
            "created_at": now_iso(),
            "decided_at": None,
            "reason": None,
            "actor": None,
            "demo": ctx.source == "replay",
            "artifacts": artifacts,
            # What a rejection can learn from: the paper's own words and the concepts it matched.
            "paper_text": f"{ctx.item.title}\n{(ctx.item.paper.abstract if ctx.item.paper else '')}",
            "matched_concepts": [row.id for row in ctx.signals.matched],
            # Filled in from your reason when you reject (see plan_rejection).
            "learning": None,
            "weight_changes": [],
        }
        ctx.approval = approval
        self.store.save_approval(approval)
        if self._open_approval_thread(approval["id"]):
            ctx.step("act", f"approval thread {approval['id']} paused at interrupt() for your decision")
        is_calendar = approval["kind"] == "calendar"
        ctx.action = {
            "type": "calendar.add" if is_calendar else "reading_queue.add",
            "status": "pending_approval",
            "approval_id": approval["id"],
            "requires_approval": True,
        }
        ctx.tools.append(
            {
                "name": "approval.request",
                "args": {"approval_id": approval["id"], "kind": approval["kind"]},
                "ok": True,
                "result": "waiting for the researcher",
            }
        )
        ctx.step(
            "act",
            ("calendar entry" if is_calendar else "reading-queue addition")
            + " prepared and held behind the approval gate",
        )

    def _own_vocabulary(self, profile: Profile) -> set[str]:
        words: set[str] = set()
        texts = [profile.my_method, profile.my_constraint, profile.my_evaluation, profile.tagline]
        texts += [term for concept in profile.concepts for facet in concept.facets for term in facet]
        texts += [f"{p.get('title', '')} {p.get('abstract', '')}" for p in self.library(profile)]
        for text in texts:
            for token in textutil.tokens(text or ""):
                words.add(token)
                words.update(part for part in re.split(r"[-/]", token) if part)
        return words

    def _node_record(self, ctx: RunContext) -> dict[str, Any]:
        assert ctx.signals is not None
        judgement = ctx.judgement
        record = {
            "trace_id": ctx.trace_id,
            "run_id": ctx.run_id,
            "kind": "event",
            "scenario_id": (ctx.scenario or {}).get("id"),
            "scene": (ctx.scenario or {}).get("scene"),
            "source": ctx.source,
            "profile": {
                "id": ctx.profile.id,
                "label": ctx.profile.label,
                "display_name": ctx.profile.display_name,
            },
            "input": ctx.item.public(),
            "signals": ctx.signals.public(),
            "gate": ctx.gate,
            "cross_profile": ctx.cross_profile,
            "reasoning": {
                "engine": judgement.source if judgement else "deterministic",
                "model": judgement.model if judgement else None,
                "citation_check": judgement.citation_check if judgement else "n/a",
                "steps": ctx.steps,
                "judgement": judgement.public() if judgement else None,
                "fallback": ctx.fallback_reason,
            },
            "decision": ctx.decision,
            "decision_reason": ctx.reason,
            "action": ctx.action,
            "check_items": ctx.check_items,
            "tools": ctx.tools,
            "llm_calls": ctx.llm_calls,
            "tokens": ctx.tokens,
            "duration_ms": round((time.perf_counter() - ctx.started) * 1000, 1),
            "orchestrator": self.orchestrator,
        }
        logged = self.tracer.log(record)
        ctx.steps.append({"step": "record", "detail": f"trace {logged['trace_id']} written"})
        if ctx.source == "paste":
            return logged
        self.store.add_ledger(
            {
                "item_id": ctx.item.item_id,
                "profile_id": ctx.profile.id,
                "title": ctx.item.title,
                "content_hash": ctx.item.content_hash,
                "first_seen": now_iso()[:10],
                "last_seen": now_iso(),
                "decision": ctx.decision,
                "source": ctx.source,
                "run_id": ctx.run_id,
            }
        )
        return logged

    # -------------------------------------------------------------------- runs
    def run_demo(
        self, profile_id: str | None = None, reset: bool = True, deterministic: bool = False
    ) -> dict[str, Any]:
        """The replay scenes. ``deterministic`` keeps every judgement offline (no model
        call), which is what the page-load seed uses: opening the dashboard never
        spends tokens or waits on an agent; the Run button does."""
        profile = self.profile(profile_id)
        if not self.has_pack(profile.id):
            raise ValueError(
                f"{profile.label} has no replay pack; the six demo scenes ship with the preset "
                "profiles. Use a live arXiv scan for this profile."
            )
        if reset:
            self.store.reset_demo(profile.id)
        run_id = new_id("run")
        started = now_iso()
        contexts: list[RunContext] = []
        notes: list[str] = []
        for scenario in pack_for(profile.id, self.scenarios):
            item = Item.from_event(scenario["event"])
            ctx = self.run(
                item, profile, run_id, scenario=scenario, source="replay", deterministic=deterministic
            )
            contexts.append(ctx)
            scripted = scenario.get("demo_decision") or {}
            if scripted.get("action") and not ctx.approval:
                notes.append(
                    f"{scenario['id']}: the scripted {scripted['action']} did not run, because the "
                    f"judge did not let it act ({ctx.decision}: {ctx.reason[:160]})"
                )
            if ctx.approval and scripted.get("action"):
                self.decide_approval(
                    ctx.approval["id"],
                    scripted["action"],
                    scripted.get("reason", ""),
                    actor="demo_user",
                    parent_trace_id=ctx.trace_id,
                )
        run = {
            "run_id": run_id,
            "profile_id": profile.id,
            "kind": "demo",
            "judge": "deterministic" if deterministic or not self.judges.primary else self.judges.status()["mode"],
            "source": "replay",
            "started": started,
            "finished": now_iso(),
            "item_traces": [c.trace_id for c in contexts],
            "scenarios": [s["id"] for s in pack_for(profile.id, self.scenarios)],
            "notes": notes,
        }
        self.store.save_run(run)
        return run

    def _second_look_ids(self, profile: Profile, items: list[Item], source: str) -> set[str]:
        """The few silenced papers per scan worth a model's reading, best first.

        Candidates are new (not in the ledger), not near-duplicates, not in an
        excluded domain, and under the hold floor. Ranked by how much of your work
        they touch, then by lexical overlap; capped by LAB_RADAR_SECOND_LOOK.

        With a budget of two or more, the last slot is ranked by a different
        signal: the wording shared with your own papers, ignoring the concept
        list. A paraphrase the concept list misses is exactly the paper that
        ranks low on overlap, so one slot does not depend on it.
        """
        budget = self.settings.second_look
        if budget <= 0 or not self.judges.primary:
            return set()
        library = self.library(profile)
        preferences = self.store.preferences(pref_key(source, profile.id))
        ranked: list[tuple[float, float, str]] = []
        for item in items:
            if item.is_cfp or self.store.seen(profile.id, item.item_id, item.content_hash, ""):
                continue
            signals = scoring.compute(profile, item, library, preferences)
            if (
                signals.similarity >= scoring.DUP_SIMILARITY
                or signals.excluded
                or signals.overlap >= profile.hold_floor
            ):
                continue
            ranked.append((signals.overlap, signals.lexical, item.item_id))
        ranked.sort(reverse=True)
        if budget < 2 or len(ranked) <= budget:
            return {item_id for _, _, item_id in ranked[:budget]}
        chosen = [item_id for _, _, item_id in ranked[: budget - 1]]
        rest = sorted(ranked[budget - 1 :], key=lambda row: (row[1], row[0]), reverse=True)
        chosen.append(rest[0][2])
        return set(chosen)

    def score_paper(
        self,
        profile_id: str | None,
        title: str,
        abstract: str,
        arxiv_id: str = "",
        authors: list[str] | None = None,
        url: str = "",
    ) -> dict[str, Any]:
        """Run one pasted paper through the same pipeline, for any profile, offline.

        No ledger check (you asked for this one) and no ledger write; with a model
        configured, a paper the score silences still gets its second look.
        """
        profile = self.profile(profile_id)
        title, abstract = textutil.clean_pasted(title), textutil.clean_pasted(abstract)
        if not title or len(abstract.split()) < 12:
            raise ValueError("paste a title and an abstract of at least a dozen words")
        digest = hashlib.sha1(f"{title}\n{abstract}".encode("utf-8")).hexdigest()[:10]
        paper = {
            # 2612.00001v2 is a version of 2612.00001, not another paper.
            "arxiv_id": re.sub(r"v\d+$", "", arxiv_id.strip()) or f"paste:{digest}",
            "title": title,
            "abstract": abstract,
            "authors": authors or [],
            "published": now_iso()[:10],
            "url": url,
        }
        item = Item.from_event({"kind": "arxiv_new", "paper": paper, "provenance": "pasted"})
        run_id = new_id("run")
        started = now_iso()
        ctx = self.run(item, profile, run_id, source="paste", second_look=True)
        run = {
            "run_id": run_id,
            "profile_id": profile.id,
            "kind": "paste",
            "source": "paste",
            "started": started,
            "finished": now_iso(),
            "item_traces": [ctx.trace_id],
        }
        self.store.save_run(run)
        return run

    def score_cfp(
        self,
        profile_id: str | None,
        venue: str,
        title: str,
        scope: str,
        sources: list[dict[str, Any]],
        cfp_id: str = "",
    ) -> dict[str, Any]:
        """Check one call for papers you paste: scope against your profile, and what
        each source page says (deadline, pages, …) against the others.

        Unlike a pasted paper it goes through the ledger, so the same call pasted
        again is a duplicate and a call whose deadline changed is a revision.
        """
        profile = self.profile(profile_id)
        venue, title, scope = (venue or "").strip(), (title or "").strip(), (scope or "").strip()
        if not title or len(scope.split()) < 8:
            raise ValueError("a call for papers needs a title and a scope of at least eight words")
        clean = []
        for index, source in enumerate(sources or []):
            entry = {str(k): (str(v).strip() if v is not None else "") for k, v in dict(source).items()}
            entry.setdefault("name", f"source {index + 1}")
            if any(v for k, v in entry.items() if k not in {"name"}):
                clean.append(entry)
        if not clean:
            raise ValueError("add at least one source with what it says (e.g. its deadline)")
        cid = (cfp_id or "").strip() or "cfp:" + hashlib.sha1(f"{venue}\n{title}".lower().encode("utf-8")).hexdigest()[:10]
        item = Item.from_event(
            {
                "kind": "cfp_update",
                "provenance": "pasted",
                "cfp": {"id": cid, "venue": venue or title, "title": title, "scope": scope, "sources": clean},
            }
        )
        run_id = new_id("run")
        started = now_iso()
        ctx = self.run(item, profile, run_id, source="live")
        run = {
            "run_id": run_id,
            "profile_id": profile.id,
            "kind": "cfp",
            "source": "paste",
            "started": started,
            "finished": now_iso(),
            "item_traces": [ctx.trace_id],
        }
        self.store.save_run(run)
        return run

    def reset_learning(self, profile_id: str, actor: str = "user") -> dict[str, Any]:
        """Undo what rejections taught the live radar: weights and negative terms."""
        profile = self.profile(profile_id)
        before = self.store.preferences(profile.id)
        self.store.reset_preferences(profile.id)
        logged = self.tracer.log(
            {
                "kind": "preferences_reset",
                "profile": {"id": profile.id, "label": profile.label},
                "decision": "RESET",
                "decision_reason": "Rejection learning cleared by the researcher.",
                "action": {"type": "preferences.reset", "status": "executed", "actor": actor},
                "before": before,
                "tools": [],
                "llm_calls": 0,
                "tokens": {"input": 0, "output": 0, "total": 0},
            }
        )
        return {"before": before, "trace": logged}

    def resolve_hold(self, hold_id: str, action: str, note: str = "", actor: str = "user") -> dict[str, Any]:
        """Close a HOLD: add it to the reading queue, or dismiss it. Both are your tap."""
        hold = self.store.get_hold(hold_id)
        if hold is None:
            raise KeyError(f"unknown hold {hold_id}")
        if hold.get("status") != "open":
            raise ValueError(f"hold {hold_id} is {hold.get('status')}")
        if action not in {"queue", "dismiss"}:
            raise ValueError("action must be queue or dismiss")
        if action == "queue" and hold.get("kind") == "cfp":
            raise ValueError("a call for papers is not a paper to read: check it and dismiss it")
        queue_item = None
        # Your references file first: if it cannot be written, nothing else changes.
        bib = self._append_bibtex(hold) if action == "queue" else None
        if action == "queue":
            queue_item = {
                "id": new_id("q"),
                "profile_id": hold["profile_id"],
                "item_id": hold["item_id"],
                "title": hold["title"],
                "hold_id": hold["id"],
                "added_at": now_iso(),
                "note": (note or "").strip() or "Queued from the On hold list.",
                "actor": actor,
            }
            self.store.add_queue(queue_item)
        hold["status"] = "queued" if action == "queue" else "dismissed"
        hold["resolved_at"] = now_iso()
        hold["note"] = (note or "").strip()
        self.store.save_hold(hold)
        logged = self.tracer.log(
            {
                "run_id": hold.get("run_id"),
                "parent_trace_id": hold.get("trace_id"),
                "kind": "hold_resolved",
                "profile": {"id": hold["profile_id"]},
                "input": {"item_id": hold["item_id"], "title": hold["title"]},
                "decision": "QUEUED" if action == "queue" else "DISMISSED",
                "decision_reason": hold["note"] or ("Queued by the researcher." if action == "queue" else "Dismissed by the researcher."),
                "action": {
                    "type": "reading_queue.add" if action == "queue" else "none",
                    "status": "executed" if action == "queue" else "dismissed",
                    "actor": actor,
                    **({"bibtex": bib} if bib else {}),
                },
                "tools": [],
                "llm_calls": 0,
                "tokens": {"input": 0, "output": 0, "total": 0},
            }
        )
        hold["resolved_trace_id"] = logged["trace_id"]
        self.store.save_hold(hold)
        return {"hold": hold, "trace": logged, "queue_item": queue_item, "bibtex": bib}

    def remove_from_queue(self, queue_id: str, actor: str = "user") -> dict[str, Any] | None:
        """Take an item off the reading queue, and say so in the trace."""
        removed = self.store.remove_queue(queue_id)
        if removed is None:
            return None
        self.tracer.log(
            {
                "run_id": None,
                "parent_trace_id": None,
                "kind": "queue_removed",
                "profile": {"id": removed.get("profile_id")},
                "input": {"item_id": removed.get("item_id"), "title": removed.get("title")},
                "decision": "REMOVED",
                "decision_reason": "Removed from the reading queue by the researcher.",
                "action": {"type": "reading_queue.remove", "status": "executed", "actor": actor},
                "tools": [],
                "llm_calls": 0,
                "tokens": {"input": 0, "output": 0, "total": 0},
            }
        )
        return removed

    def run_live(
        self, profile_id: str | None = None, query: str | None = None, max_results: int | None = None
    ) -> dict[str, Any]:
        profile = self.profile(profile_id)
        # Never more than the configured cap, never fewer than one, whatever the caller sends.
        limit = max(1, min(max_results or self.settings.max_live_items, self.settings.max_live_items))
        result = self.arxiv.search(query or profile.query, max_results=limit)
        run_id = new_id("run")
        started = now_iso()
        contexts: list[RunContext] = []
        items = [
            Item.from_event({"kind": "arxiv_new", "paper": dict(paper.__dict__), "provenance": "arxiv"})
            for paper in result.papers
        ]
        second = self._second_look_ids(profile, items, "live")
        for item in items:
            contexts.append(
                self.run(item, profile, run_id, source="live", second_look=item.item_id in second)
            )
        run = {
            "run_id": run_id,
            "profile_id": profile.id,
            "kind": "live",
            "source": result.source,
            "query": result.query,
            "started": started,
            "finished": now_iso(),
            "item_traces": [c.trace_id for c in contexts],
            "warning": result.warning,
            "total": result.total,
            "second_look": sorted(second),
        }
        self.store.save_run(run)
        return run

    # ---------------------------------------------------------------- decisions
    def decide_approval(
        self,
        approval_id: str,
        action: str,
        reason: str = "",
        actor: str = "user",
        parent_trace_id: str | None = None,
    ) -> dict[str, Any]:
        """Your tap. Checked here, then applied by resuming the approval's paused
        LangGraph thread (``Command(resume=...)``); without LangGraph, or for an
        approval made before its thread existed, it is applied directly."""
        approval = self.store.get_approval(approval_id)
        if approval is None:
            raise KeyError(f"unknown approval {approval_id}")
        if approval["status"] != "pending":
            raise ValueError(f"approval {approval_id} is {approval['status']}")
        if action not in {"approve", "reject"}:
            raise ValueError("action must be approve or reject")
        reason = (reason or "").strip()
        if action == "reject" and not reason:
            raise ValueError("a rejection needs a reason")
        thread = self.approval_thread(approval_id)
        if thread and "human" in thread["next"]:
            from langgraph.types import Command

            self._approval_graph.invoke(
                Command(
                    resume={"action": action, "reason": reason, "actor": actor, "parent_trace_id": parent_trace_id}
                ),
                {"configurable": {"thread_id": approval_id}},
            )
            error = self._approval_errors.pop(approval_id, None)
            if error is not None:
                raise error
            result = self._approval_results.pop(approval_id, None)
            if result is not None:
                return result
        return self._apply_decision(
            approval_id, action, reason, actor, parent_trace_id,
            gate={"orchestrator": self.orchestrator, "interrupt": False},
        )

    def _apply_decision(
        self,
        approval_id: str,
        action: str,
        reason: str,
        actor: str,
        parent_trace_id: str | None,
        gate: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        approval = self.store.get_approval(approval_id)
        if approval is None or approval["status"] != "pending":
            raise ValueError(f"approval {approval_id} is no longer pending")
        profile = self.profiles[approval["profile_id"]]
        changes: list[dict[str, Any]] = []
        queue_item: dict[str, Any] | None = None
        if action == "approve" and approval.get("kind") == "calendar":
            written = self._append_calendar(approval)  # first: a failure changes nothing
            approval["status"] = "approved"
            decision = "APPROVED"
            action_record = {"type": "calendar.add", "status": "executed", "actor": actor}
            if written:
                action_record["calendar"] = written
        elif action == "approve":
            # The file outside the radar's state is written first: if it fails, nothing
            # (queue, approval) has changed and the decision can simply be retried.
            bib = self._append_bibtex(approval)
            approval["status"] = "approved"
            queue_item = {
                "id": new_id("q"),
                "profile_id": profile.id,
                "item_id": approval["item_id"],
                "title": approval["title"],
                "approval_id": approval["id"],
                "added_at": now_iso(),
                "note": (approval.get("artifacts") or {}).get("suggested_action", ""),
                "actor": actor,
            }
            self.store.add_queue(queue_item)
            decision = "APPROVED"
            action_record = {
                "type": "reading_queue.add",
                "status": "executed",
                "queue_id": queue_item["id"],
            }
            if bib:
                action_record["bibtex"] = bib
        else:
            approval["status"] = "rejected"
            approval["learning"] = self.plan_rejection(approval, reason)
            changes = self._learn_from_rejection(approval)
            decision = "REJECTED"
            calendar = approval.get("kind") == "calendar"
            action_record = {
                "type": "calendar.add" if calendar else "reading_queue.add",
                "status": "rejected",
                "effect": "not added to your calendar" if calendar else "not added to the reading queue",
            }

        approval["reason"] = reason or None
        approval["actor"] = actor
        approval["decided_at"] = now_iso()
        approval["weight_changes"] = changes
        self.store.save_approval(approval)

        trace = {
            "run_id": approval["run_id"],
            "kind": "approval",
            "scenario_id": None,
            "scene": "approval gate",
            "source": "replay" if approval.get("demo") else "live",
            "parent_trace_id": parent_trace_id or approval["trace_id"],
            "approval_id": approval["id"],
            "profile": {"id": profile.id, "label": profile.label, "display_name": profile.display_name},
            "input": {
                "id": approval["item_id"],
                "title": approval["title"],
                "kind": approval["kind"],
            },
            "reasoning": {
                "engine": "approval_gate",
                "model": None,
                "steps": [
                    {"step": "approval.request", "detail": f"{approval['kind']} for {approval['item_id']}"},
                    {
                        "step": f"approval.{action}",
                        "detail": (reason or "approved without a note") if action == "reject" else "approved by the researcher",
                    },
                    {
                        "step": "preference.update",
                        "detail": (
                            "; ".join(
                                f"{c['label']} {c['from']} → {c['to']}" for c in changes
                            )
                            or "no preference change"
                        ),
                    },
                ],
            },
            "decision": decision,
            "decision_reason": reason or (
                "Deadline added to your calendar file."
                if approval.get("kind") == "calendar"
                else "Approved into the reading queue."
            ),
            "action": action_record,
            "weight_changes": changes,
            "check_items": [],
            "tools": [
                {
                    "name": (
                        ("calendar.add" if action == "approve" else "calendar.skip")
                        if approval.get("kind") == "calendar"
                        else ("reading_queue.add" if action == "approve" else "reading_queue.skip")
                    ),
                    "args": {"item_id": approval["item_id"]},
                    "ok": True,
                    "result": approval["status"],
                }
            ],
            "llm_calls": 0,
            "tokens": {"input": 0, "output": 0, "total": 0},
            "duration_ms": 0.0,
            "orchestrator": self.orchestrator,
            "approval_gate": gate or {},
        }
        logged = self.tracer.log(trace)
        approval["decision_trace_id"] = logged["trace_id"]
        self.store.save_approval(approval)
        return {"approval": approval, "trace": logged, "queue_item": queue_item}

    def _append_bibtex(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """The one write outside the radar's own state, and only after your tap.

        Appends the entry to your references file (``LAB_RADAR_BIB`` or
        ``<home>/references.bib``; replay approvals go to a demo copy). The same
        paper is never written twice; a different paper whose key would clash
        gets a suffixed key (``Park2026Wind`` → ``Park2026Winda``).
        """
        text = ((record.get("artifacts") or {}).get("bibtex") or "").strip()
        if not text:
            return None
        match = re.match(r"@(\w+)\{([^,]+),", text)
        if not match:
            return None
        key = match.group(2).strip()
        path = self.settings.demo_bib_path if record.get("demo") else self.settings.bib_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.store._lock:
            return self._write_bibtex(path, text, match, key, record)

    def _write_bibtex(self, path: Path, text: str, match: re.Match, key: str, record: dict[str, Any]) -> dict[str, Any]:
        existing = _read_exact(path)
        index = entry_index(existing)
        mine = (parse_bibtex(text) or [{}])[0]
        already = find_existing(
            mine.get("title") or record.get("title") or "", mine.get("arxiv_id", ""), mine.get("doi", ""), index
        )
        if already:
            # Already in your file, perhaps under a key you chose: never a second copy.
            return {"path": str(path), "key": already, "status": "already_present"}
        chosen, _ = unique_key(key, record.get("title") or "", {k: v["title"] for k, v in index.items()})
        if chosen != key:
            text = f"@{match.group(1)}{{{chosen}," + text[match.end() :]
        nl = "\r\n" if "\r\n" in existing else "\n"  # the file's own line ending
        entry = text.replace("\r\n", "\n").replace("\n", nl)
        _atomic_write(path, existing + (nl if existing and not existing.endswith(nl * 2) else "") + entry + nl)
        return {"path": str(path), "key": chosen, "status": "appended", "renamed_from": key if chosen != key else None}

    def plan_rejection(self, approval: dict[str, Any], reason: str) -> dict[str, Any]:
        """What a rejection with this reason would teach the radar, before it does.

        Learning follows the researcher's words, not a guess:
        - a concept is lowered only when the reason names it (one of its topic
          terms or its label) and the paper matched it; the concepts that define a
          collision are never lowered, and the plan says so;
        - a negative term is a word or two-word phrase from the reason that also
          appears in the paper, and is not part of the collision vocabulary.
        A reason that names nothing in the paper teaches nothing.
        """
        profile = self.profiles[approval["profile_id"]]
        core = {cid for group in profile.collision_sets() for cid in group}
        reason_l = (reason or "").lower()
        paper = (approval.get("paper_text") or approval.get("title") or "").lower()
        matched = set(approval.get("matched_concepts") or [c.id for c in profile.concepts])

        def says(term: str) -> bool:
            term = term.lower().strip()
            return len(term) > 2 and bool(
                re.search(r"(?<![a-z0-9])" + re.escape(term).replace(r"\-", "[- ]?") + r"(?![a-z0-9])", reason_l)
            )

        # A clause that says the researcher wants a topic is not a reason to lower it:
        # "energy-aware planning is exactly what I want, but the venue is weak".
        clauses = [c for c in re.split(r"\b(?:but|however|although|though)\b|[;,.]", reason_l) if c.strip()]
        # Praise is not dislike: "great paper on cluttered terrain", "the MILP baseline
        # is fine too", "X is the only thing I care about".
        wanted_cue = re.compile(
            r"\b(?:want|wanted|like|love|need|interested|interesting|relevant|exactly|keep|useful|"
            r"important|great|good|fine|nice|excellent|helpful|solid|strong|care|cares|valuable)\b"
        )
        refusal_cue = re.compile(r"\b(?:not|no|never|don't|dont|stop|less|without)\b")

        # "never stop showing me lawnmower papers" asks for more, not less.
        keep_cue = re.compile(
            r"\b(?:never|don'?t|do not|dont)\s+stop\b|\bkeep\s+(?:showing|sending|them|these)\b"
            r"|\bmore\s+(?:of|about|on)\b|\bnot\s+(?:the\s+)?(?:problem|issue)\b"
            # "I do not dislike Dubins arcs", "hardware-in-the-loop is missing" (wants it).
            r"|\b(?:not|never|don'?t)\s+(?:dislike|mind|object)\b|\b(?:is|are)\s+missing\b|\blacks?\b"
            # "More lawnmower please", "not enough lawnmower detail", "I would never reject …".
            r"|^\s*more\b|\bmore\s+\w+\s+please\b|\bnot\s+enough\b|\btoo\s+(?:little|few)\b"
            r"|\b(?:never|wouldn'?t|would\s+not|don'?t|do\s+not)\s+(?:reject|skip|filter|hide|drop)\b"
        )

        def wanted(term: str) -> bool:
            pattern = re.escape(term.lower().strip()).replace(r"\-", "[- ]?")
            for clause in clauses:
                if re.search(r"(?<![a-z0-9])" + pattern + r"(?![a-z0-9])", clause):
                    if keep_cue.search(clause):
                        return True
                    if wanted_cue.search(clause) and not refusal_cue.search(clause):
                        return True
            return False

        named: list[str] = []
        protected: list[str] = []
        kept_wanted: list[str] = []
        for concept in profile.concepts:
            topic_terms = list(concept.facets[0]) if concept.facets else []
            hits = [t for t in topic_terms + [concept.label] if says(t)]
            if concept.id not in matched or not hits:
                continue
            if all(wanted(t) for t in hits):
                kept_wanted.append(concept.id)
                continue
            (protected if concept.id in core else named).append(concept.id)

        core_vocab: set[str] = set()
        for concept in profile.concepts:
            if concept.id in core or concept.id in named:
                for facet in concept.facets:
                    for term in facet:
                        core_vocab.update(textutil.tokens(term))
        paper_tokens = textutil.tokens(paper)
        own = self._own_vocabulary(profile)
        kept_own: list[str] = []
        kept_wanted_terms: list[str] = []
        words = [w for w in textutil.content_terms(reason) if not w.isdigit()]
        terms: list[str] = []
        used: set[str] = set(_GENERIC_RESEARCH_WORDS)
        raw = re.findall(r"[a-z][a-z0-9\-]+", reason_l)
        # "without turn-rate modelling": a word under a negation is what the paper lacks,
        # not what the researcher wants less of. It is skipped only when the paper
        # itself says it lacks it ("no turn-rate modelling"); "no lawnmower please"
        # about a paper full of lawnmower patterns still teaches "lawnmower".
        negations = {"no", "not", "without", "lacks", "lacking", "missing", "never"}
        paper_words = re.findall(r"[a-z][a-z0-9\-]+", paper)
        lacked: set[str] = set()
        for index, token in enumerate(paper_words):
            if token in negations:
                for later in paper_words[index + 1 : index + 4]:
                    lacked.update(textutil.tokens(later))
        for index, token in enumerate(raw):
            if token in negations:
                for later in raw[index + 1 : index + 4]:
                    used.update(textutil.tokens(later) & lacked)
        for a, b in zip(raw, raw[1:]):  # two-word phrases that the paper also uses
            phrase = f"{a} {b}"
            parts = textutil.tokens(a) | textutil.tokens(b)
            if phrase in paper and not (parts & (core_vocab | used)) and all(textutil.tokens(x) for x in (a, b)):
                if parts & _MARKUP_WORDS:
                    used.update(parts)
                    continue
                if wanted(phrase):
                    kept_wanted_terms.append(phrase)
                    used.update(parts)
                    continue
                if parts & own:
                    kept_own.extend(sorted(parts & own))
                    used.update(parts)
                    continue
                if phrase not in terms:
                    terms.append(phrase)
                used.update(textutil.tokens(phrase))
        for word in words:
            if word in used or word in core_vocab or word not in paper_tokens or len(word) < 4:
                continue
            if word in _MARKUP_WORDS:
                continue
            if wanted(word):
                kept_wanted_terms.append(word)
                continue
            if word in own:
                kept_own.append(word)
                continue
            if word not in terms:
                terms.append(word)
        terms = terms[:3]

        current = self.store.preferences(approval.get("pref_key") or approval["profile_id"])
        changes = []
        for cid in named:
            concept = profile.concept(cid)
            old = float(current.get("weights", {}).get(cid, concept.weight))
            new = max(0.1, round(old - 0.12, 2))
            if new != old:
                changes.append({"concept_id": cid, "label": concept.label, "from": old, "to": new})
        already = set(current.get("negative_terms", []))
        new_terms = [t for t in terms if t not in already]
        if changes or new_terms:
            explanation = "From your reason: " + "; ".join(
                [f"lower {c['label']} {c['from']} → {c['to']}" for c in changes]
                + ([f"quieter on papers about {', '.join(new_terms)}"] if new_terms else [])
            )
        else:
            explanation = (
                "Your reason names nothing this paper says, so nothing is learned. "
                "To teach the radar, say what made it irrelevant (e.g. “agricultural coverage is not my topic”)."
            )
        if protected:
            explanation += " · " + ", ".join(profile.concept(c).label for c in protected) + (
                " named, but it defines a collision and is never lowered by a rejection "
                "(change its weight in the profile if you mean it)"
            )
        if kept_wanted:
            explanation += " · " + ", ".join(profile.concept(c).label for c in kept_wanted) + (
                " is named as something you want, so it is not lowered"
            )
        kept_wanted_terms = list(dict.fromkeys(kept_wanted_terms))
        if kept_wanted_terms:
            explanation += " · " + ", ".join(kept_wanted_terms) + (
                " is named as something you want, so it does not become a negative term"
            )
        kept_own = list(dict.fromkeys(kept_own))
        if kept_own:
            explanation += " · " + ", ".join(kept_own) + (
                " is your own vocabulary (your method, constraint or papers), so it never becomes a negative term"
            )
        return {
            "concept_ids": [c["concept_id"] for c in changes],
            "weight_changes": changes,
            "negative_terms": new_terms,
            "protected": protected,
            "own_words_kept": kept_own,
            "wanted_kept": kept_wanted,
            "wanted_terms_kept": kept_wanted_terms,
            "basis": "reason" if (changes or new_terms) else "none",
            "explanation": explanation,
        }

    def _append_calendar(self, approval: dict[str, Any]) -> dict[str, Any] | None:
        """Add an approved CFP deadline to your deadlines.ics (LAB_RADAR_ICS).

        One event per call (its UID is the CFP id): approving a moved deadline
        replaces the old event instead of leaving both. Only after your tap; demo
        approvals go to a demo copy. Lines are folded at 75 octets (RFC 5545).
        """
        entry = (approval.get("artifacts") or {}).get("calendar") or {}
        deadline = entry.get("deadline")
        if not deadline or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(deadline)):
            raise ValueError(f"not a calendar date: {deadline!r}")
        import os as _os
        from datetime import date as _date

        today = _os.environ.get("LAB_RADAR_TODAY") or _date.today().isoformat()
        if not approval.get("demo") and str(deadline) < today:
            # Approved long after it was asked: a past deadline is not written.
            raise ValueError(f"the deadline {deadline} has already passed; reject this one instead")
        path = self.settings.demo_ics_path if approval.get("demo") else self.settings.ics_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.store._lock:
            return self._write_calendar(path, entry, deadline, approval)

    def _write_calendar(self, path: Path, entry: dict[str, Any], deadline: str, approval: dict[str, Any]) -> dict[str, Any]:
        existing = _read_exact(path)
        if existing.strip() and "BEGIN:VCALENDAR" not in existing:
            raise ValueError(f"{path} is not an iCalendar file; refusing to overwrite it")
        uid = f"{re.sub(r'[^A-Za-z0-9._:-]', '-', str(approval['item_id']))}@lab-radar"
        day = deadline.replace("-", "")
        # Only the radar's own event is touched; every other line of your calendar
        # (to-dos, time zones, its name, other events) stays byte for byte.
        ours = None
        replaced = None
        for match in re.finditer(r"BEGIN:VEVENT\r?\n.*?END:VEVENT(?:\r?\n)?", existing, re.S):
            if f"UID:{uid}" in re.sub(r"\r?\n[ \t]", "", match.group(0)):
                old = re.search(r"DTSTART;VALUE=DATE:(\d{8})", match.group(0))
                if old and old.group(1) == day:
                    return {"path": str(path), "uid": uid, "status": "already_present", "deadline": deadline}
                replaced = old.group(1) if old else "?"
                ours = match
                break

        def text(value: str) -> str:
            return (
                str(value or "").replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
                .replace("\r", " ").replace("\n", " ")
                # Every other line or paragraph separator and control character too
                # (U+2028, U+0085, NEL…): some calendar readers break lines on them.
                .translate({c: " " for c in [*range(0, 32), 0x7F, *range(0x80, 0xA0), 0x2028, 0x2029]})
            )

        def fold(line: str) -> str:
            data = line.encode("utf-8")
            if len(data) <= 75:
                return line
            parts, current = [], b""
            for char in line:
                encoded = char.encode("utf-8")
                if len(current) + len(encoded) > (75 if not parts else 74):
                    parts.append(current.decode("utf-8"))
                    current = b""
                current += encoded
            parts.append(current.decode("utf-8"))
            return "\r\n ".join(parts)

        lines = [
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTAMP:{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
            f"DTSTART;VALUE=DATE:{day}",
            f"SUMMARY:{text('Deadline: ' + (entry.get('venue') or '') + ' — ' + (entry.get('title') or ''))}",
        ]
        if entry.get("url") and re.match(r"https?://", str(entry["url"])):
            # URL is a URI value, not TEXT: commas and semicolons stay as they are.
            lines.append("URL:" + re.sub(r"[\s\x00-\x1f]", "", str(entry["url"])))
        lines.append("END:VEVENT")
        # iCalendar is CRLF; a calendar someone keeps with LF keeps LF.
        nl = "\n" if existing.strip() and "\r\n" not in existing else "\r\n"
        event = nl.join(fold(line).replace("\r\n", nl) for line in lines) + nl
        if ours is not None:
            body = existing[: ours.start()] + event + existing[ours.end():]
        elif existing.strip():
            end = existing.rfind("END:VCALENDAR")
            if end < 0:
                raise ValueError(f"{path} has no END:VCALENDAR; refusing to edit it")
            body = existing[:end] + event + existing[end:]
        else:
            body = "\r\n".join(
                ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//lab-radar//deadlines//EN", event.rstrip("\r\n"), "END:VCALENDAR"]
            ) + "\r\n"
        _atomic_write(path, body)
        result = {"path": str(path), "uid": uid, "status": "appended", "deadline": deadline}
        if replaced:
            result.update(status="replaced", previous=f"{replaced[:4]}-{replaced[4:6]}-{replaced[6:]}")
        return result

    def _learn_from_rejection(self, approval: dict[str, Any]) -> list[dict[str, Any]]:
        """Apply a planned learning (``approval['learning']``) and record what changed."""
        learning = approval.get("learning") or {}
        key = approval.get("pref_key") or approval["profile_id"]
        current = self.store.preferences(key)
        profile = self.profiles[approval["profile_id"]]
        core = {cid for group in profile.collision_sets() for cid in group}
        ids = list(learning.get("concept_ids") or ([learning["concept_id"]] if learning.get("concept_id") else []))
        weight_changes: list[dict[str, Any]] = []
        weights: dict[str, float] = {}
        for cid in ids:
            concept = profile.concept(cid)
            if concept is None or cid in core:
                continue  # the core of the profile is not unlearned by a rejection
            old = float(current.get("weights", {}).get(cid, concept.weight))
            new = max(0.1, round(old - 0.12, 2))
            if new != old:
                weights[cid] = new
                weight_changes.append({"concept_id": cid, "label": concept.label, "from": old, "to": new})
        existing = set(current.get("negative_terms", []))
        negative = [str(t) for t in learning.get("negative_terms", []) if str(t).strip() and str(t) not in existing]
        if weights or negative:
            self.store.update_preferences(key, weights, negative)
        approval["learned"] = {"weight_changes": weight_changes, "negative_terms": negative}
        return weight_changes

    def undo_learning(self, approval_id: str, actor: str = "user") -> dict[str, Any]:
        """Revert what one rejection taught, and only that."""
        approval = self.store.get_approval(approval_id)
        if approval is None:
            raise KeyError(f"unknown approval {approval_id}")
        if approval.get("status") != "rejected":
            raise ValueError("only a rejection taught the radar something")
        if approval.get("learning_undone"):
            raise ValueError("this rejection's learning was already undone")
        learned = approval.get("learned") or {"weight_changes": approval.get("weight_changes", []), "negative_terms": []}
        key = approval.get("pref_key") or approval["profile_id"]
        restored = self.store.revert_preferences(
            key,
            {c["concept_id"]: (c["to"], c["from"]) for c in learned.get("weight_changes", [])},
            learned.get("negative_terms", []),
        )
        # A weight a later rejection moved again stays as it is; the rejection keeps
        # that change on record so undo can be tried again once the later one is undone.
        remaining = [c for c in learned.get("weight_changes", []) if c["concept_id"] in restored["skipped"]]
        approval["learned"] = {"weight_changes": remaining, "negative_terms": []}
        if remaining:
            approval["learning_partly_undone"] = now_iso()
        else:
            approval["learning_undone"] = now_iso()
        self.store.save_approval(approval)
        trace = self.tracer.log(
            {
                "run_id": approval.get("run_id"),
                "parent_trace_id": approval.get("trace_id"),
                "kind": "learning_undone",
                "profile": {"id": approval["profile_id"]},
                "input": {"item_id": approval["item_id"], "title": approval["title"]},
                "decision": "UNDONE",
                "decision_reason": "The researcher undid what this rejection taught.",
                "action": {"type": "preferences.revert", "status": "executed", "actor": actor, "restored": restored},
                "tools": [],
                "llm_calls": 0,
                "tokens": {"input": 0, "output": 0, "total": 0},
            }
        )
        return {"approval": approval, "restored": restored, "trace": trace, "preferences": self.store.preferences(key)}

    # -------------------------------------------------------------------- feed
    def feed(self, run_id: str | None = None, profile_id: str | None = None) -> dict[str, Any]:
        run = (
            self.store.get_run(run_id)
            if run_id
            else self.store.latest_run(profile_id or self.profile().id)
        )
        if run is None or run.get("profile_id") not in self.profiles:
            # No run yet, or the run belongs to a profile that has since been deleted.
            return {"run": None, "items": [], "stats": self._stats([]), "traces": []}
        traces = self.tracer.read(run_id=run["run_id"])
        events = [t for t in traces if t.get("kind") == "event"]
        cards: list[dict[str, Any]] = []
        for index, trace in enumerate(events):
            approval = self.store.approval_for_trace(trace["trace_id"])
            decision = trace.get("decision", "SILENT")
            reason = trace.get("decision_reason", "")
            rejection = None
            if approval and approval.get("status") == "rejected":
                decision = "REJECTED"
                reason = approval.get("reason") or reason
                rejection = {
                    "reason": approval.get("reason"),
                    "decided_at": approval.get("decided_at"),
                    "actor": approval.get("actor"),
                    "weight_changes": approval.get("weight_changes", []),
                    "negative_terms": (approval.get("learned") or {}).get("negative_terms", []),
                    "explanation": (approval.get("learning") or {}).get("explanation"),
                    "learning_undone": approval.get("learning_undone"),
                }
            scenario = next(
                (s for s in self.scenarios.get("scenarios", []) if s["id"] == trace.get("scenario_id")),
                None,
            )
            judgement = (trace.get("reasoning") or {}).get("judgement") or {}
            cards.append(
                {
                    "trace_id": trace["trace_id"],
                    "index": index,
                    "scenario_id": trace.get("scenario_id"),
                    "scenario_note": (scenario or {}).get("note"),
                    "scene": trace.get("scene"),
                    "decision": decision,
                    "reason": reason,
                    "input": trace.get("input", {}),
                    "signals": trace.get("signals", {}),
                    "judgement": judgement,
                    "approval": (
                        {"id": approval["id"], "status": approval["status"], "kind": approval["kind"]}
                        if approval
                        else None
                    ),
                    "rejection": rejection,
                    "check_items": trace.get("check_items", []),
                    "cross_profile": trace.get("cross_profile", []),
                    "engine": (trace.get("reasoning") or {}).get("engine"),
                    # Why the configured judge did not write this card, if it did not.
                    "fallback": (trace.get("reasoning") or {}).get("fallback"),
                    "gate": trace.get("gate", {}),
                    "llm_calls": trace.get("llm_calls", 0),
                    "tokens": trace.get("tokens", {"input": 0, "output": 0, "total": 0}),
                    "duration_ms": trace.get("duration_ms", 0),
                    "action": trace.get("action", {}),
                }
            )
        payload = {
            "run": run,
            "profile": self.profiles[run["profile_id"]].public(),
            "items": cards,
            "traces": traces,
            "stats": self._stats(cards),
        }
        return payload

    @staticmethod
    def _stats(cards: list[dict[str, Any]]) -> dict[str, int]:
        counts = {"act": 0, "silent": 0, "silent_duplicate": 0, "hold": 0, "rejected": 0}
        for card in cards:
            key = {
                "ACT": "act",
                "SILENT": "silent",
                "SILENT_DUPLICATE": "silent_duplicate",
                "HOLD": "hold",
                "REJECTED": "rejected",
            }.get(card["decision"])
            if key:
                counts[key] += 1
        counts["events"] = len(cards)
        return counts

"""The agent's reach beyond the score, the evidence a model verdict needs, and what
happens to a HOLD after the run that raised it.

The model is scripted through the real deepagents graph; no key, no network.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_scenarios import _econ_profile, _scripted_model, _sentences

ROOT = Path(__file__).resolve().parents[1]

# A held-out paraphrase from data/eval/uav_rl.json: the researcher's problem (several
# drones, a turn limit, planning) in words the profile's facets do not contain.
PARAPHRASE = {
    "arxiv_id": "2612.00001",
    "title": "Learning Feasible Maneuvers for Multi-Drone Pursuit under Turn Constraints",
    "abstract": (
        "We study pursuit with several drones whose turning is constrained by their dynamics. "
        "Each pursuer runs a learned policy whose actions are restricted to kinematically "
        "feasible maneuvers. With four pursuers in simulation the capture time drops by a fifth "
        "compared with an unconstrained policy that is projected afterwards."
    ),
    "authors": ["A. Author"],
    "published": "2026-12-01",
    "url": "https://arxiv.org/abs/2612.00001",
}
PROTEIN = {
    "arxiv_id": "2612.00004",
    "title": "Protein Folding with Diffusion Models",
    "abstract": (
        "We train a diffusion model for protein structure prediction. The model is evaluated "
        "on CASP15 targets and improves the median GDT score by four points over the baseline."
    ),
    "authors": ["B. Author"],
    "published": "2026-12-01",
    "url": "https://arxiv.org/abs/2612.00004",
}
JUNK = (
    "A Survey of Quadcopter Path Planning Under Dubins Constraints in Popular Science Writing",
    "This survey reviews how popular science magazines describe quadcopter path planning. We "
    "count mentions of Dubins curves and the word constraint in 300 magazine articles. No "
    "algorithm is proposed and no experiment is run; results are a content analysis of journalism.",
)


def _scenario_paper(scenario_id):
    data = json.loads((ROOT / "data" / "scenarios.json").read_text(encoding="utf-8"))
    return next(s for s in data["scenarios"] if s["id"] == scenario_id)["event"]["paper"]


def _fake_arxiv(engine, *papers):
    from lab_radar.models import Paper

    def search(query, max_results=12):
        return SimpleNamespace(
            papers=[Paper.from_dict(dict(p)) for p in papers],
            source="live",
            query=query,
            warning=None,
            total=len(papers),
        )

    engine.arxiv.search = search


def _answer(collides_if=None, quotes=True, read_first=True):
    """The agent's final Table: verdict chosen from what read_paper returned."""

    def answer(results):
        paper = results["call_1"].content if "call_1" in results else ""
        abstract = paper.split("\n\n", 1)[-1]
        verdict = "collides" if (collides_if and collides_if in paper) else "unrelated"
        if collides_if is None:
            verdict = "collides"
        lines = _sentences(abstract)[:3] if quotes else []
        lines = (lines + ["not stated"] * 3)[:3]
        rows = [
            {"axis": axis, "mine": "m", "theirs": "t", "evidence": quote, "note": "n"}
            for axis, quote in zip(("Method", "Constraint", "Evaluation"), lines)
        ]
        return "Table", {
            "verdict": verdict,
            "verdict_reason": f"judged {verdict} from the abstract",
            "headline": "h",
            "rationale": "r",
            "comparison": rows,
            "suggested_action": "s",
        }

    if not read_first:
        return [answer]
    return [lambda r: ("read_paper", {}), lambda r: ("list_my_work", {}), answer]


def _keyed_engine(home, monkeypatch, script, **env):
    pytest.importorskip("deepagents")
    langchain_anthropic = pytest.importorskip("langchain_anthropic")
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    monkeypatch.setattr(langchain_anthropic, "ChatAnthropic", lambda **kwargs: _scripted_model(script))
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "auto")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return RadarEngine(Settings.load(home))


def _by_title(feed, fragment):
    return next(c for c in feed["items"] if fragment in c["input"]["title"])


# ------------------------------------------------------------- the second look
def test_the_agent_raises_a_paraphrased_collision_the_score_silenced(home, monkeypatch):
    engine = _keyed_engine(home, monkeypatch, _answer(collides_if="pursuer"))
    _fake_arxiv(engine, PARAPHRASE, PROTEIN)
    feed = engine.feed(engine.run_live("uav_rl")["run_id"])

    raised = _by_title(feed, "Pursuit")
    assert raised["signals"]["overlap"] < engine.profile("uav_rl").hold_floor
    assert raised["decision"] == "HOLD"
    assert raised["gate"]["raised_by_judge"] is True
    assert raised["approval"] is None, "the judge can raise a paper, never act on it alone"
    assert raised["engine"] == "deep_agent" and raised["llm_calls"] >= 2

    other = _by_title(feed, "Protein")
    assert other["decision"] == "SILENT"
    assert other["gate"]["second_look"]["verdict"] == "unrelated"
    assert [h["item_id"] for h in engine.store.holds(status="open")] == ["2612.00001"]


def test_second_looks_are_capped_per_scan(home, monkeypatch):
    engine = _keyed_engine(
        home, monkeypatch, _answer(collides_if="pursuer"), LAB_RADAR_SECOND_LOOK="1"
    )
    _fake_arxiv(engine, PARAPHRASE, PROTEIN)
    feed = engine.feed(engine.run_live("uav_rl")["run_id"])
    assert sum(1 for c in feed["items"] if c["llm_calls"]) == 1


def test_without_a_model_the_score_alone_decides(engine):
    _fake_arxiv(engine, PARAPHRASE)
    feed = engine.feed(engine.run_live("uav_rl")["run_id"])
    card = feed["items"][0]
    assert card["decision"] == "SILENT" and card["llm_calls"] == 0


# -------------------------------------------------- a model verdict needs evidence
def test_a_collides_verdict_without_quotes_falls_back(home, monkeypatch, capsys):
    from lab_radar import cli

    _keyed_engine(home, monkeypatch, _answer(quotes=False))
    assert cli.main(["--home", str(home), "check", "--profile", "uav_rl"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "needs at least 2 distinct verbatim quote" in out


def test_an_agent_that_never_reads_the_paper_falls_back(home, monkeypatch):
    abstract = _scenario_paper("uav_lookahead_act")["abstract"]
    quotes = _sentences(abstract)[:3]

    def answer(results):
        rows = [
            {"axis": a, "mine": "m", "theirs": "t", "evidence": q, "note": "n"}
            for a, q in zip(("Method", "Constraint", "Evaluation"), quotes)
        ]
        return "Table", {"verdict": "collides", "verdict_reason": "r", "headline": "h", "rationale": "r", "comparison": rows, "suggested_action": "s"}

    engine = _keyed_engine(home, monkeypatch, [answer])
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    trace = next(t for t in feed["traces"] if t.get("scenario_id") == "uav_lookahead_act")
    assert "without calling read_paper" in (trace["reasoning"]["fallback"] or "")
    assert not trace["reasoning"]["engine"].startswith("deep_agent")


def test_check_says_when_the_demo_misses_an_outcome(home, monkeypatch, capsys):
    """A live judge may hold the scene the demo rejects; check must not stay green."""
    from lab_radar import cli

    # collides on everything but the agricultural paper, which it calls unrelated
    def script_answer(results):
        name, table = _answer(collides_if=None)[-1](results)
        if "Agricultural" in results["call_1"].content:
            table["verdict"] = "unrelated"
        return name, table

    _keyed_engine(home, monkeypatch, [lambda r: ("read_paper", {}), lambda r: ("list_my_work", {}), script_answer])
    assert cli.main(["--home", str(home), "check", "--profile", "uav_rl"]) == 1
    out = capsys.readouterr().out
    assert "REJECTED MISSING" in out
    assert "scripted reject did not run" in out


def test_the_rule_does_not_call_a_lone_keyword_a_collision(engine):
    run = engine.score_paper("uav_rl", *JUNK)
    card = engine.feed(run["run_id"])["items"][0]
    assert card["judgement"].get("verdict") != "collides"
    assert card["decision"] != "ACT"


# ------------------------------------------------------------------- holds
def test_a_hold_comes_back_until_you_resolve_it(engine):
    _fake_arxiv(engine, _scenario_paper("uav_mec_judge_hold"))

    first = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert first["decision"] == "HOLD"
    hold_id = first["action"]["hold_id"]

    again = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert again["decision"] == "HOLD"
    assert again["gate"]["duplicate"]["type"] == "still_held"
    assert again["llm_calls"] == 0
    assert len(engine.store.holds(status="open")) == 1

    result = engine.resolve_hold(hold_id, "dismiss", "adjacent, not mine")
    assert result["trace"]["decision"] == "DISMISSED"
    with pytest.raises(ValueError):
        engine.resolve_hold(hold_id, "dismiss")

    third = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert third["decision"] == "SILENT_DUPLICATE"


def test_holds_api_queues_a_held_paper(home, monkeypatch):
    from tests.test_hardening import _client

    app_module, client = _client(home, monkeypatch)
    client.post("/api/demo", json={"profile": "uav_rl"})
    holds = client.get("/api/holds?profile=uav_rl").json()["holds"]
    assert len(holds) == 2  # the CFP clash and the judge hold
    target = next(h for h in holds if h["item_id"] == "2512.01522")

    queued = client.post(f"/api/holds/{target['id']}/queue", json={"note": "read the MEC section"})
    assert queued.status_code == 200
    assert any(q.get("hold_id") == target["id"] for q in queued.json()["queue"])
    assert len(queued.json()["holds"]) == 1
    assert client.post(f"/api/holds/{target['id']}/queue").status_code == 409
    assert client.post(f"/api/holds/{target['id']}/explode").status_code == 404

    boot = client.get("/api/bootstrap?profile=uav_rl").json()
    assert len(boot["holds"]) == 1


def test_a_demo_replay_clears_its_own_holds(engine):
    engine.run_demo("uav_rl")
    engine.run_demo("uav_rl")
    assert len(engine.store.holds(status="open", profile_id="uav_rl")) == 2


# ------------------------------------------------------- one pasted paper, offline
def test_a_pasted_paper_is_scored_for_a_custom_profile_offline(engine):
    profile = _econ_profile(engine)
    run = engine.score_paper(
        profile.id,
        "Minimum Wage Hikes and Teen Employment: Evidence from County Panels",
        "We estimate the employment effect of state minimum wage increases on teenagers using a "
        "county panel and a difference-in-differences design with county fixed effects. A 10 % "
        "increase lowers teen employment by 1.1 percentage points in the first year.",
    )
    card = engine.feed(run["run_id"])["items"][0]
    assert card["decision"] in {"ACT", "HOLD"}
    assert card["input"]["id"].startswith("paste:")
    approvals = len(engine.store.approvals(status="pending"))
    holds = len(engine.store.holds(status="open"))
    # pasting it again points at what is already waiting, and raises nothing new
    again = engine.score_paper(
        profile.id,
        "Minimum Wage Hikes and Teen Employment: Evidence from County Panels",
        card["input"]["abstract"],
    )
    second = engine.feed(again["run_id"])["items"][0]
    assert second["gate"]["duplicate"]["type"] in {"pending_approval", "still_held"}
    assert second["llm_calls"] == 0
    assert len(engine.store.approvals(status="pending")) == approvals
    assert len(engine.store.holds(status="open")) == holds


def test_score_api_validates_its_input(home, monkeypatch):
    from tests.test_hardening import _client

    _, client = _client(home, monkeypatch)
    ok = client.post("/api/score", json={"profile": "uav_rl", "title": JUNK[0], "abstract": JUNK[1]})
    assert ok.status_code == 200 and len(ok.json()["items"]) == 1
    assert client.post("/api/score", json={"profile": "nope", "title": "t", "abstract": JUNK[1]}).status_code == 404
    assert client.post("/api/score", json={"profile": "uav_rl", "title": "t", "abstract": "too short"}).status_code == 422


# ------------------------------------------------- both orchestrators, same record
@pytest.mark.parametrize("langgraph", ["1", "0"])
def test_silenced_items_record_their_action_on_both_orchestrators(home, monkeypatch, langgraph):
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.setenv("LAB_RADAR_LANGGRAPH", langgraph)
    engine = RadarEngine(Settings.load(home))
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    actions = {c["decision"]: c["action"].get("status") for c in feed["items"]}
    assert actions["SILENT"] == "silenced"
    assert actions["SILENT_DUPLICATE"] == "duplicate_skipped"

"""What a reviewer tried to break: fake quotes, verdicts without evidence, a rejection
that unlearns the researcher's own topic, revisions, and the approval's real effect.

No key, no network.
"""

from __future__ import annotations

import json

import pytest

from tests.test_recall_and_holds import (
    _answer,
    _fake_arxiv,
    _keyed_engine,
    _scenario_paper,
)


# ------------------------------------------------------------------ the quote check
def test_ellipsis_fragments_and_repeats_are_not_evidence():
    from lab_radar.judges import validate_citations

    abstract = (
        "We present a lookahead planner that expands Dubins arcs inside a receding-horizon search. "
        "In simulation with 8 fixed-wing UAVs it reduces mission completion time by 12 %."
    )
    fragments = [{"axis": "Method", "evidence": "e ... e ... e ... e ... e"}]
    assert validate_citations(fragments, abstract)[1] == 0

    stitched = [{"axis": "Method", "evidence": "We present a lookahead ... receding-horizon search"}]
    assert validate_citations(stitched, abstract)[1] == 0, "every piece needs four words"

    fair = [{"axis": "Method", "evidence": "We present a lookahead planner … inside a receding-horizon search"}]
    assert validate_citations(fair, abstract)[1] == 1

    sentence = "In simulation with 8 fixed-wing UAVs it reduces mission completion time by 12 %."
    repeated = [{"axis": a, "evidence": sentence} for a in ("Method", "Constraint", "Evaluation")]
    assert validate_citations(repeated, abstract)[1] == 1


@pytest.mark.parametrize(
    "sentence, quote",
    [
        ("The learned planner doesn't reduce mission completion time on fixed-wing swarms.",
         "learned planner reduce mission completion time on fixed-wing swarms"),
        ("The learned planner hardly reduces mission completion time on fixed-wing swarms.",
         "The learned planner reduces mission completion time on fixed-wing swarms"),
        ("Our planner rarely keeps the turn-rate limit of fixed-wing swarms in simulation.",
         "Our planner keeps the turn-rate limit of fixed-wing swarms in simulation"),
        ("We find that the learned planner does not improve completion time over Dubins search.",
         "We find that the learned planner … improve completion time over Dubins search"),
        ("No baseline beats the planner, and the planner does not beat any baseline either.",
         "No baseline beats the planner, and the planner does beat any baseline either"),
    ],
)
def test_a_quote_that_drops_or_skips_a_negation_is_not_evidence(sentence, quote):
    from lab_radar.judges import validate_citations

    assert validate_citations([{"axis": "Evaluation", "evidence": quote}], sentence)[1] == 0
    assert validate_citations([{"axis": "Evaluation", "evidence": sentence}], sentence)[1] == 1


def test_fake_quotes_cannot_raise_an_off_topic_paper(home, monkeypatch, capsys):
    from lab_radar import cli

    def fake_table(results):
        rows = [
            {"axis": a, "mine": "m", "theirs": "t", "evidence": "e ... e ... e ... e ... e", "note": "n"}
            for a in ("Method", "Constraint", "Evaluation")
        ]
        return "Table", {"verdict": "collides", "verdict_reason": "r", "headline": "h", "rationale": "r", "comparison": rows, "suggested_action": "s"}

    _keyed_engine(home, monkeypatch, [lambda r: ("read_paper", {}), lambda r: ("list_my_work", {}), fake_table])
    assert cli.main(["--home", str(home), "check", "--profile", "uav_rl"]) == 1
    assert "citation check failed" in capsys.readouterr().out


# -------------------------------------------------------- every verdict needs evidence
def test_an_unrelated_verdict_without_quotes_cannot_silence(home, monkeypatch):
    def unquoted(results):
        rows = [
            {"axis": a, "mine": "m", "theirs": "not stated", "evidence": "not stated", "note": "n"}
            for a in ("Method", "Constraint", "Evaluation")
        ]
        return "Table", {"verdict": "unrelated", "verdict_reason": "r", "headline": "h", "rationale": "r", "comparison": rows, "suggested_action": "s"}

    engine = _keyed_engine(home, monkeypatch, [lambda r: ("read_paper", {}), lambda r: ("list_my_work", {}), unquoted])
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    act = next(c for c in feed["items"] if c["scenario_id"] == "uav_lookahead_act")
    assert not act["engine"].startswith("deep_agent")
    assert "needs at least 1 distinct verbatim quote" in (act["fallback"] or "")


def test_the_agent_must_look_at_the_researchers_work(home, monkeypatch):
    engine = _keyed_engine(home, monkeypatch, [lambda r: ("read_paper", {}), _answer()[-1]])
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    act = next(c for c in feed["items"] if c["scenario_id"] == "uav_lookahead_act")
    assert "without looking at the researcher's work" in (act["fallback"] or "")


# ---------------------------------------------------------------- rejection learning
def test_one_live_rejection_does_not_unlearn_the_core_topic(engine):
    paper = dict(_scenario_paper("uav_lookahead_act"), arxiv_id="2612.07777")
    _fake_arxiv(engine, paper)
    card = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert card["decision"] == "ACT"

    approval = engine.store.get_approval(card["approval"]["id"])
    plan = engine.plan_rejection(approval, "turn-rate lookahead for multi-UAV planning is not for now")
    assert plan["weight_changes"] == [], "both matched concepts are the core"
    own = engine._own_vocabulary(engine.profile("uav_rl"))
    assert not any(term in own for term in plan["negative_terms"])

    engine.decide_approval(card["approval"]["id"], "reject", "not now")
    prefs = engine.store.preferences("uav_rl")
    assert "turn_rate" not in prefs.get("weights", {})
    assert "multi_uav_planning" not in prefs.get("weights", {})
    assert "lookahead" not in prefs.get("negative_terms", [])


def test_rejection_learning_can_be_undone(home, monkeypatch):
    from tests.test_hardening import _client

    _, client = _client(home, monkeypatch)
    app_engine_prefs = {"weights": {"energy_aware": 0.26}, "negative_terms": ["lawnmower"]}
    from lab_radar.config import Settings
    from lab_radar.store import Store

    Store(Settings.load(home)).update_preferences("uav_rl", app_engine_prefs["weights"], app_engine_prefs["negative_terms"])
    reset = client.post("/api/preferences/uav_rl/reset")
    assert reset.status_code == 200
    assert reset.json()["before"]["weights"] == {"energy_aware": 0.26}
    assert reset.json()["preferences"].get("weights", {}) == {}
    assert client.post("/api/preferences/nope/reset").status_code == 404


# ---------------------------------------------------------------- the approval's effect
def test_approving_appends_the_bibtex_once(engine, home, monkeypatch):
    monkeypatch.setenv("LAB_RADAR_BIB", str(home / "mine.bib"))
    paper = dict(_scenario_paper("uav_lookahead_act"), arxiv_id="2612.08888")
    _fake_arxiv(engine, paper)
    card = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    result = engine.decide_approval(card["approval"]["id"], "approve")

    bib = result["trace"]["action"]["bibtex"]
    assert bib["status"] == "appended" and bib["path"].endswith("mine.bib")
    text = (home / "mine.bib").read_text(encoding="utf-8")
    assert text.count(bib["key"]) == 1 and "2612.08888" in text

    engine.store.save_approval(dict(engine.store.get_approval(card["approval"]["id"]), status="pending"))
    again = engine.decide_approval(card["approval"]["id"], "approve")
    assert again["trace"]["action"]["bibtex"]["status"] == "already_present"
    assert (home / "mine.bib").read_text(encoding="utf-8").count(bib["key"]) == 1


def test_a_demo_approval_never_touches_your_references(engine, home, monkeypatch):
    monkeypatch.setenv("LAB_RADAR_BIB", str(home / "mine.bib"))
    run = engine.run_demo("uav_rl")
    act = next(c for c in engine.feed(run["run_id"])["items"] if c["decision"] == "ACT")
    engine.decide_approval(act["approval"]["id"], "approve")
    assert not (home / "mine.bib").exists()
    assert engine.settings.demo_bib_path.exists()


def test_a_cfp_hold_cannot_be_queued_as_a_paper(engine):
    engine.run_demo("uav_rl")
    cfp = next(h for h in engine.store.holds(status="open") if h["kind"] == "cfp")
    with pytest.raises(ValueError):
        engine.resolve_hold(cfp["id"], "queue")
    assert engine.resolve_hold(cfp["id"], "dismiss")["hold"]["status"] == "dismissed"


# -------------------------------------------------------------------- revisions
def test_a_revised_abstract_is_scored_again(engine):
    paper = _scenario_paper("uav_battery_noise")
    _fake_arxiv(engine, paper)
    engine.run_live("uav_rl")
    _fake_arxiv(engine, paper)
    assert engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]["decision"] == "SILENT_DUPLICATE"

    revised = dict(paper, abstract=paper["abstract"] + " Version 2 adds a flight-time model.")
    _fake_arxiv(engine, revised)
    card = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert card["decision"] != "SILENT_DUPLICATE"
    assert card["gate"]["revision_of"]["first_seen"]


# ------------------------------------------------------------ unattended + eval
def test_watch_scores_an_inbox_without_a_button(home, monkeypatch, capsys):
    from lab_radar import cli

    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    inbox = home / "inbox"
    inbox.mkdir()
    paper = _scenario_paper("uav_lookahead_act")
    (inbox / "new.json").write_text(json.dumps({"title": paper["title"], "abstract": paper["abstract"]}), encoding="utf-8")
    (inbox / "broken.txt").write_text("only a title", encoding="utf-8")

    assert cli.main(["--home", str(home), "watch", "--inbox", str(inbox), "--once"]) == 0
    out = capsys.readouterr()
    assert "* ACT" in out.out
    assert (inbox / "done" / "new.json").exists() and (inbox / "failed" / "broken.txt").exists()
    assert cli.main(["--home", str(home), "watch"]) == 2


def test_eval_reports_tuning_and_held_out_reach_separately(home, monkeypatch, capsys):
    from lab_radar import cli

    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    assert cli.main(["--home", str(home), "eval", "--profile", "uav_rl"]) == 0
    out = capsys.readouterr().out
    assert "tuning    collisions surfaced 8/8 · noise surfaced 0/8" in out
    assert "held_out  collisions surfaced" in out
    assert not (home / "state" / "holds.json").exists(), "eval runs in a throwaway home"


# ------------------------------------------------------------------ small contracts
def test_malformed_model_json_is_a_judge_error_not_a_crash():
    from lab_radar.judges import JudgeError, _extract_json

    for text in ('{"verdict": "collides",}', "[1, 2, 3]", "no json here", '```json\n{"a": \n```'):
        with pytest.raises(JudgeError):
            _extract_json(text)
    assert _extract_json('```json\n{"verdict": "collides"}\n```') == {"verdict": "collides"}


def test_old_style_arxiv_ids_lose_their_version_too():
    from lab_radar.arxiv_client import ArxivClient

    xml = (
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        "<entry><id>http://arxiv.org/abs/hep-th/9901001v3</id><title>Old style</title></entry>"
        "<entry><id>http://arxiv.org/abs/2401.01234v12</id><title>New style</title></entry>"
        "</feed>"
    )
    papers = ArxivClient._parse(ArxivClient.__new__(ArxivClient), xml)
    assert [p.arxiv_id for p in papers] == ["hep-th/9901001", "2401.01234"]


def test_same_title_with_different_identifiers_is_two_papers():
    from lab_radar.bibtex import find_existing

    index = {"lee2024survey": {"title": "a survey", "eprint": "2401.00001", "doi": ""}}
    assert find_existing("A Survey", "2402.00002", "", index) is None
    assert find_existing("A Survey", "", "", index) == "lee2024survey"
    assert find_existing("Another", "2401.00001v2", "", index) == "lee2024survey"

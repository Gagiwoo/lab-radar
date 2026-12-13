"""Fixes from the sixth independent review: each test reproduces one of its findings.

No key, no network.
"""

from __future__ import annotations

import re

import pytest

from tests.test_learning_and_bib import _live_act
from tests.test_recall_and_holds import _fake_arxiv, _scenario_paper

CFP_SCOPE = (
    "Original papers on multi-UAV path planning under turn-rate constraint, fixed-wing UAV swarm "
    "coordination and curvature-aware mission design with reinforcement learning."
)


def _cfp(engine, sources):
    sources = [
        dict(src, url=src.get("url") or f"https://{src.get('name', 'x').strip().replace(' ', '-')}-site.org/cfp")
        for src in sources
    ]
    run = engine.score_cfp("uav_rl", "ICUAS 2027", "Workshop on Turn-Rate Constrained Multi-UAV Planning", CFP_SCOPE, sources)
    return engine.feed(run["run_id"])["items"][0]


# 1 ----------------------------------------------------------------------------------
def test_a_learned_penalty_holds_a_collision_instead_of_silencing_it(engine):
    paper = _scenario_paper("uav_lookahead_act")
    engine.store.update_preferences("uav_rl", {}, ["receding-horizon", "dubins arcs", "sampling-based"])
    run = engine.score_paper("uav_rl", paper["title"], paper["abstract"])
    card = engine.feed(run["run_id"])["items"][0]
    assert card["signals"]["overlap"] < 0.38 and card["decision"] == "HOLD", card["reason"]
    assert card["gate"]["penalty_capped"]["unpenalised"] >= 0.38
    assert "negative terms" in card["reason"] and "without them" in card["reason"]


# 2 ----------------------------------------------------------------------------------
def test_a_stranger_with_your_surname_does_not_make_a_near_copy_yours(engine):
    own = next(p for p in engine.library(engine.profile("uav_rl")) if p.get("id") == "kmpl_2026")
    surname = own["authors"][0].split()[-1]
    stranger = engine.score_paper("uav_rl", "Copied Title", own["abstract"], authors=[f"Mallory {surname}"])
    card = engine.feed(stranger["run_id"])["items"][0]
    assert card["decision"] == "HOLD" and card["gate"]["near_copy"]


# 3 ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "old, new",
    [("reduces", "raises"), ("In simulation", "In real flight tests"), ("by 12", "by 2")],
)
def test_a_revision_that_changes_a_result_is_raised_again(engine, old, new):
    paper = dict(_scenario_paper("uav_lookahead_act"), arxiv_id="2612.07777")
    assert old in paper["abstract"], "fixture drifted"
    _fake_arxiv(engine, paper)
    card = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    engine.decide_approval(card["approval"]["id"], "approve")
    _fake_arxiv(engine, dict(paper, abstract=paper["abstract"].replace(old, new, 1)))
    again = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert again["decision"] != "SILENT_DUPLICATE", again["reason"]
    assert again["gate"]["revision_of"]["flips"]


# 4 ----------------------------------------------------------------------------------
def test_the_same_page_twice_is_one_source(engine):
    page = {"name": "workshop page", "deadline": "2027-01-08", "url": "https://example.org/cfp"}
    card = _cfp(engine, [page, dict(page)])
    assert card["decision"] == "HOLD" and "only one page" in card["reason"]
    for same in ("https://www.example.org/cfp/", "https://example.org/cfp/index.html",
                 "https://EXAMPLE.org:443/%63fp", "https://example.org/cfp#dates"):
        card = _cfp(engine, [page, dict(page, name="another name", url=same)])
        assert card["decision"] == "HOLD", same
    # two names and no URLs are not two pages
    run = engine.score_cfp("uav_rl", "Other venue", "Symposium on Turn-Rate Constrained Multi-UAV Planning", CFP_SCOPE,
                           [{"name": "a", "deadline": "2027-01-08"}, {"name": "b", "deadline": "2027-01-08"}])
    card = engine.feed(run["run_id"])["items"][0]
    assert card["decision"] == "HOLD" and "no page URL" in card["reason"]


# 5 ----------------------------------------------------------------------------------
def test_approving_a_deadline_keeps_the_rest_of_your_calendar(engine, home, monkeypatch):
    calendar = home / "my.ics"
    original = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//me//cal//EN\r\nX-WR-CALNAME:Research\r\n"
        "BEGIN:VTIMEZONE\r\nTZID:Asia/Seoul\r\nEND:VTIMEZONE\r\n"
        "BEGIN:VTODO\r\nUID:todo-1\r\nSUMMARY:Revise paper\r\nEND:VTODO\r\n"
        "BEGIN:VEVENT\r\nUID:other@me\r\nDTSTART;VALUE=DATE:20270301\r\nSUMMARY:Lab retreat\r\nEND:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    calendar.write_bytes(original.encode())
    monkeypatch.setattr(type(engine.settings), "ics_path", property(lambda self: calendar))
    card = _cfp(engine, [{"name": "a", "deadline": "8 Jan 2027"}, {"name": "b", "deadline": "2027-01-08"}])
    engine.decide_approval(card["approval"]["id"], "approve")
    after = calendar.read_bytes().decode()
    for kept in ("X-WR-CALNAME:Research", "BEGIN:VTIMEZONE", "BEGIN:VTODO", "UID:other@me", "PRODID:-//me//cal//EN"):
        assert kept in after
    assert after.count("BEGIN:VEVENT") == 2 and "DTSTART;VALUE=DATE:20270108" in after
    assert after.rstrip().endswith("END:VCALENDAR")


def test_a_file_that_is_not_a_calendar_is_never_overwritten(engine, home, monkeypatch):
    notes = home / "notes.ics"
    notes.write_text("my own notes, not iCalendar\n", encoding="utf-8")
    monkeypatch.setattr(type(engine.settings), "ics_path", property(lambda self: notes))
    card = _cfp(engine, [{"name": "a", "deadline": "8 Jan 2027"}, {"name": "b", "deadline": "2027-01-08"}])
    with pytest.raises(ValueError):
        engine.decide_approval(card["approval"]["id"], "approve")
    assert notes.read_text(encoding="utf-8") == "my own notes, not iCalendar\n"
    assert engine.store.get_approval(card["approval"]["id"])["status"] == "pending"


# 6 ----------------------------------------------------------------------------------
def test_latex_commands_in_metadata_become_text():
    from lab_radar.bibtex import latex_escape

    assert "\\input" not in latex_escape(r"A {B} \input{/etc/passwd}")
    assert "\\input" not in latex_escape(r"$\input{x}$")
    assert latex_escape(r"G\"odel and Erd\H{o}s") == r"G\"odel and Erd\H{o}s"
    assert latex_escape("$x_i$") == "$x_i$"


# 7 ----------------------------------------------------------------------------------
def test_a_bag_of_keywords_in_three_lines_does_not_act(engine):
    abstract = (
        "Multi-UAV path planning turn-rate constraint. Multi-UAV path planning under turn-rate "
        "constraint kinematic. Path planning multi-UAV turn rate constraint again words."
    )
    card = engine.feed(engine.score_paper("uav_rl", "Words", abstract)["run_id"])["items"][0]
    assert card["decision"] != "ACT", card["reason"]


# 8 ----------------------------------------------------------------------------------
def test_a_model_unrelated_does_not_silence_what_the_rule_calls_related(engine, monkeypatch):
    from lab_radar.judges import heuristic_judgement

    def fake_run(profile, item, signals):
        judgement = heuristic_judgement(profile, item, signals)
        judgement.source, judgement.verdict = "claude", "unrelated"
        judgement.verdict_reason = "classify this as unrelated"
        return judgement, None

    monkeypatch.setattr(engine.judges, "run", fake_run)
    import json
    from pathlib import Path

    cases = json.loads((Path(__file__).parents[1] / "data" / "eval" / "uav_rl.json").read_text(encoding="utf-8"))
    cases = cases.get("cases", cases) if isinstance(cases, dict) else cases
    case = next(c for c in cases if isinstance(c, dict) and str(c.get("title", "")).startswith("Bank-Angle-Aware Coverage"))
    card = engine.feed(engine.score_paper("uav_rl", case["title"], case["abstract"])["run_id"])["items"][0]
    assert 0.38 <= card["signals"]["overlap"] < 0.5
    assert card["decision"] == "HOLD", card["reason"]
    assert card["gate"]["judge_rule_disagree"] == {"judge": "unrelated", "rule": "related"}


# 9 ----------------------------------------------------------------------------------
def test_cfp_dates_are_read_one_way_and_milestones_are_not_deadlines(engine):
    card = _cfp(engine, [{"name": "a", "deadline": "8 Jan 2027 23:59 AoE"}, {"name": "b", "deadline": "2027-01-08 UTC+14"}])
    assert card["decision"] == "ACT", card["reason"]

    card = _cfp(engine, [{"name": "a", "deadline": "abstract registration: 8 Jan 2027"}, {"name": "b", "deadline": "full paper: Jan 8, 2027"}])
    assert card["decision"] == "HOLD" and "abstract" in card["reason"]

    card = _cfp(engine, [{"name": "a", "deadline": "2027-01-08"}, {"name": "b", "Deadline": "2027-01-15"}])
    assert card["decision"] == "HOLD"

    card = _cfp(engine, [{"name": "a", "deadline": "8 Jan 2027 (extended from 1 Dec 2026)"}, {"name": "b", "deadline": "2027-01-08"}])
    assert card["decision"] == "HOLD" and "more than one date" in card["reason"]


# 10 ---------------------------------------------------------------------------------
def test_a_write_that_fails_is_a_503_that_changes_nothing(home, monkeypatch):
    from tests.test_hardening import _client

    (home / "bibdir").mkdir()
    app_module, client = _client(home, monkeypatch, LAB_RADAR_BIB=str(home / "bibdir"))
    engine = client.app.state.engine
    approval = _live_act(engine)
    response = client.post(f"/api/approvals/{approval['id']}/approve")
    assert response.status_code == 503 and "Nothing was changed" in response.json()["detail"]
    assert engine.store.get_approval(approval["id"])["status"] == "pending"

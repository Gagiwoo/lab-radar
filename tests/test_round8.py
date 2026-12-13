"""Fixes from the eighth independent review: each test reproduces one of its findings.

No key, no network.
"""

from __future__ import annotations

import json
import os

import pytest

from tests.test_recall_and_holds import _fake_arxiv, _scenario_paper

SCOPE = (
    "Original papers on multi-UAV path planning under turn-rate constraint, fixed-wing UAV swarm "
    "coordination and curvature-aware mission design with reinforcement learning."
)
TITLE = "Workshop on Turn-Rate Constrained Multi-UAV Planning"


def _card(engine, run):
    return engine.feed(run["run_id"])["items"][0]


# 1: following a held card's advice is judged again --------------------------------------
def test_a_held_call_pasted_again_with_a_second_page_is_judged_again(engine):
    one = [{"name": "workshop", "deadline": "8 Jan 2027", "url": "https://ws-a.org/cfp"}]
    held = _card(engine, engine.score_cfp("uav_rl", "ICUAS 2027", TITLE, SCOPE, one))
    assert held["decision"] == "HOLD" and "second source" in " ".join(held["check_items"])
    two = one + [{"name": "main", "deadline": "2027-01-08", "url": "https://conf-b.org/dates"}]
    again = _card(engine, engine.score_cfp("uav_rl", "ICUAS 2027", TITLE, SCOPE, two))
    assert again["decision"] == "ACT", again["reason"]
    assert not engine.store.holds(status="open", profile_id="uav_rl"), "the old hold is closed"


def test_a_near_copy_pasted_again_with_your_authors_is_yours(engine):
    own = next(p for p in engine.library(engine.profile("uav_rl")) if p.get("id") == "kmpl_2026")
    first = _card(engine, engine.score_paper("uav_rl", "Copy", own["abstract"]))
    assert first["decision"] == "HOLD" and first["gate"]["near_copy"]
    again = _card(engine, engine.score_paper("uav_rl", "Copy", own["abstract"], authors=own["authors"]))
    assert again["decision"] == "SILENT_DUPLICATE", again["reason"]


# 3: a field named as an influence is not a collision ---------------------------------------
def test_a_mention_of_your_field_does_not_make_the_rule_act(engine):
    abstract = (
        "Inspired by multi-UAV path planning under turn-rate constraints, we study sourdough fermentation. "
        "Like multi-UAV path planning under turn-rate constraints, dough rising has limits on how fast it can turn. "
        "We bake 40 loaves and measure crumb density with a kitchen scale."
    )
    card = _card(engine, engine.score_paper("uav_rl", "Sourdough Starters", abstract))
    assert card["decision"] != "ACT", card["reason"]


# 4: a date that is not this call's firm deadline --------------------------------------------
@pytest.mark.parametrize(
    "said",
    [
        "8 Jan 2027 (tentative)",
        "The deadline is no longer 8 Jan 2027",
        "Last year's deadline was 8 Jan 2027",
        "The conference takes place on 8 Jan 2027",
        "Tutorial proposals due 8 Jan 2027",
    ],
)
def test_a_date_that_is_not_a_firm_paper_deadline_holds(said):
    from lab_radar.models import CallForPapers

    cfp = CallForPapers(id="x", venue="v", title="t", scope="s", sources=[
        {"name": "a", "deadline": said, "url": "https://a-site.org"},
        {"name": "b", "deadline": "2027-01-08", "url": "https://b-site.org"},
    ])
    assert cfp.deadline_check("2026-12-11")["problem"], said


def test_a_cancelled_call_holds():
    from lab_radar.models import CallForPapers

    cfp = CallForPapers(id="x", venue="v", title="t", scope="This workshop has been cancelled.", sources=[
        {"name": "a", "deadline": "2027-01-08", "url": "https://a-site.org"},
        {"name": "b", "deadline": "2027-01-08", "url": "https://b-site.org"},
    ])
    assert "cancelled" in cfp.deadline_check("2026-12-11")["problem"]


# 5: a symlinked references.bib is written through --------------------------------------------
def test_a_symlinked_bib_is_written_through(home, monkeypatch):
    from tests.test_learning_and_bib import _live_act

    target = home / "paper-repo" / "refs.bib"
    target.parent.mkdir()
    target.write_text("@misc{mine, title={Mine}}\n", encoding="utf-8")
    link = home / "references.bib"
    link.symlink_to(target)
    monkeypatch.setenv("LAB_RADAR_BIB", str(link))
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    engine = RadarEngine(Settings.load(home))
    approval = _live_act(engine)
    engine.decide_approval(approval["id"], "approve")
    assert link.is_symlink() and os.path.realpath(link) == str(target)
    assert target.read_text(encoding="utf-8").count("@") == 2


# 6: pages that are one page, or one site --------------------------------------------------------
@pytest.mark.parametrize(
    "second",
    [
        "https://conf.org/cfp?utm_source=x",
        "https://conf.org/a/../cfp",
        "https://conf.org//cfp",
        "https://conf.org./cfp",
        "https://m.conf.org/cfp",
        "https://web.archive.org/web/2026/https://conf.org/cfp",
        "https://workshops.conf.org/dates",
        "https:///cfp",
    ],
)
def test_one_page_or_one_site_is_one_source(second):
    from lab_radar.models import CallForPapers

    cfp = CallForPapers(id="x", venue="v", title="t", scope="s", sources=[
        {"name": "a", "deadline": "2027-01-08", "url": "https://conf.org/cfp"},
        {"name": "b", "deadline": "2027-01-08", "url": second},
    ])
    assert cfp.deadline_check("2026-12-11")["sources"] < 2, second


def test_a_source_without_a_url_can_still_disagree():
    from lab_radar.models import CallForPapers

    cfp = CallForPapers(id="x", venue="v", title="t", scope="s", sources=[
        {"name": "a", "deadline": "2027-01-08", "url": "https://a-site.org"},
        {"name": "b", "deadline": "2027-01-08", "url": "https://b-site.org"},
        {"name": "mailing list", "deadline": "TBA"},
    ])
    assert "mailing list" in cfp.deadline_check("2026-12-11")["problem"]


# 7: a penalty that demotes ACT says so ------------------------------------------------------------
def test_a_penalty_that_demotes_an_act_is_on_the_card(engine):
    paper = _scenario_paper("uav_lookahead_act")
    engine.store.update_preferences("uav_rl", {}, ["dubins arcs"])
    card = _card(engine, engine.score_paper("uav_rl", paper["title"], paper["abstract"]))
    assert "dubins arcs" in card["reason"] and "lowered it" in card["reason"], card["reason"]


# 8: material revisions of a decided paper -----------------------------------------------------------
@pytest.mark.parametrize(
    "change",
    [
        lambda a: a + " Our main theorem is flawed and this article is superseded.",
        lambda a: a + " Real flight tests confirm it.",
    ],
)
def test_an_added_result_or_retraction_is_raised_again(engine, change):
    paper = dict(_scenario_paper("uav_lookahead_act"), arxiv_id="2612.04444")
    _fake_arxiv(engine, paper)
    card = _card(engine, engine.run_live("uav_rl"))
    engine.decide_approval(card["approval"]["id"], "reject", "dubins arcs are not my topic")
    _fake_arxiv(engine, dict(paper, abstract=change(paper["abstract"])))
    again = _card(engine, engine.run_live("uav_rl"))
    assert again["decision"] != "SILENT_DUPLICATE", again["reason"]


def test_a_retitled_copy_of_a_rejected_paper_stays_rejected(engine):
    from tests.test_learning_and_bib import _live_act

    approval = _live_act(engine)
    engine.decide_approval(approval["id"], "reject", "lawnmower patterns are not my topic")
    paper = _scenario_paper("uav_agri_act_rejected")
    card = _card(engine, engine.score_paper("uav_rl", "A Completely New Title", paper["abstract"]))
    assert card["decision"] == "SILENT_DUPLICATE" and card["gate"]["duplicate"]["type"] == "same_as_decided"


# 10: the watch inbox keeps authors -----------------------------------------------------------------
def test_the_inbox_reads_authors_and_arxiv_id(tmp_path):
    from lab_radar.cli import _read_inbox_file

    path = tmp_path / "p.json"
    path.write_text(json.dumps({"title": "T", "abstract": "A", "authors": "D. Kim and J. Park", "arxiv_id": "2612.00001v2"}))
    item = _read_inbox_file(path)
    assert item["authors"] == ["D. Kim", "J. Park"] and item["arxiv_id"] == "2612.00001v2"


# low: one initial is not enough to call a near copy yours --------------------------------------------
def test_one_initials_only_author_does_not_make_a_near_copy_yours(engine):
    own = next(p for p in engine.library(engine.profile("uav_rl")) if p.get("id") == "kmpl_2026")
    initials = next(a for a in own["authors"] if "." in a)
    card = _card(engine, engine.score_paper("uav_rl", "Copy", own["abstract"], authors=[initials]))
    assert card["decision"] == "HOLD" and card["gate"].get("near_copy")

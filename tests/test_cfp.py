"""The CFP half: pasted calls, claims computed from the sources, normalised dates,
a changed deadline as an event, and a calendar entry (never a reading-queue item)."""

from __future__ import annotations

import json

import pytest

SCOPE = (
    "Original papers on multi-UAV path planning under turn-rate constraint, fixed-wing UAV swarm "
    "coordination and curvature-aware mission design with reinforcement learning."
)


def _cfp(engine, *deadlines, title="Workshop on Turn-Rate Constrained Multi-UAV Planning"):
    sources = [
        {"name": f"page {i + 1}", "deadline": d, "url": f"https://conf{i + 1}-site.org/cfp"}
        for i, d in enumerate(deadlines)
    ]
    run = engine.score_cfp("uav_rl", "ICUAS 2027", title, SCOPE, sources)
    return engine.feed(run["run_id"])["items"][0]


def test_dates_are_normalised_before_they_are_compared():
    from lab_radar.models import normalise_date

    for text in ("2027-01-08", "8 Jan 2027", "January 8, 2027", "Jan. 8th 2027", "Deadline: 8 January 2027"):
        assert normalise_date(text) == "2027-01-08", text
    assert normalise_date("01/08/2027") is None, "ambiguous slash dates are not guessed"
    assert normalise_date("2027-02-30") is None


def test_the_same_deadline_in_two_formats_is_not_a_conflict_and_proposes_a_calendar_entry(engine):
    card = _cfp(engine, "8 Jan 2027", "2027-01-08")
    assert card["decision"] == "ACT"
    assert "deadline 2027-01-08, the same on all 2 sources" in card["reason"]
    approval = engine.store.get_approval(card["approval"]["id"])
    assert approval["kind"] == "calendar"

    result = engine.decide_approval(approval["id"], "approve")
    assert result["queue_item"] is None and engine.store.queue("uav_rl") == [], "a CFP is not a paper to read"
    ics = engine.settings.ics_path.read_text(encoding="utf-8")
    assert "DTSTART;VALUE=DATE:20270108" in ics and ics.count("BEGIN:VEVENT") == 1
    assert result["trace"]["action"]["calendar"]["status"] == "appended"


def test_sources_that_disagree_are_held_with_what_each_one_says(engine):
    card = _cfp(engine, "8 Jan 2027", "15 Jan 2027")
    assert card["decision"] == "HOLD" and card["approval"] is None
    assert any("8 Jan 2027 vs 15 Jan 2027" in item for item in card["check_items"])


def test_a_changed_deadline_is_an_event_not_a_duplicate(engine):
    first = _cfp(engine, "8 Jan 2027", "2027-01-08")
    assert first["decision"] == "ACT"
    same = _cfp(engine, "8 Jan 2027", "2027-01-08")
    assert same["decision"] == "SILENT_DUPLICATE"
    moved = _cfp(engine, "8 Jan 2027", "22 Jan 2027")
    assert moved["decision"] == "HOLD"
    assert moved["gate"].get("revision_of"), "the deadline changed since it was first seen"


def test_a_relevant_cfp_with_no_readable_deadline_is_held(engine):
    run = engine.score_cfp("uav_rl", "ICUAS 2027", "Workshop on Turn-Rate Constrained Multi-UAV Planning", SCOPE,
                           [{"name": "workshop page", "url": "https://example.org/cfp"}])
    card = engine.feed(run["run_id"])["items"][0]
    assert card["decision"] == "HOLD" and "no source states a deadline" in card["reason"]


def test_cfp_over_http_cli_and_inbox(home, monkeypatch, capsys):
    from lab_radar import cli
    from tests.test_hardening import _client

    _, client = _client(home, monkeypatch)
    bad = client.post("/api/cfp", json={"title": "x", "scope": "too short", "sources": []})
    assert bad.status_code == 422
    good = client.post(
        "/api/cfp",
        json={"profile": "uav_rl", "venue": "ICUAS 2027", "title": "Workshop on UAV Teams", "scope": SCOPE,
              "sources": [{"name": "page", "deadline": "8 Jan 2027", "url": "https://ws-site.org/cfp"},
                          {"name": "main", "deadline": "2027-01-08", "url": "https://conf-site.org/dates"}]},
    )
    assert good.status_code == 200 and good.json()["items"][0]["decision"] == "ACT"

    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    assert cli.main(["--home", str(home), "cfp", "--profile", "uav_rl", "--title", "Workshop on Swarms",
                     "--scope", SCOPE, "--source", "a|8 Jan 2027|https://a-site.org", "--source", "b|15 Jan 2027|https://b-site.org"]) == 0
    assert '"decision": "HOLD"' in capsys.readouterr().out

    inbox = home / "inbox"
    inbox.mkdir()
    (inbox / "call.json").write_text(json.dumps({
        "kind": "cfp", "venue": "AIAA 2027", "title": "Fixed-Wing Swarm Workshop", "scope": SCOPE,
        "sources": [{"name": "page", "deadline": "2027-02-01", "url": "https://ws-site.org/cfp"},
                    {"name": "main", "deadline": "1 Feb 2027", "url": "https://conf-site.org/dates"}],
    }), encoding="utf-8")
    assert cli.main(["--home", str(home), "watch", "--inbox", str(inbox), "--once"]) == 0
    assert "* ACT" in capsys.readouterr().out
    assert (inbox / "done" / "call.json").exists()


@pytest.mark.parametrize(
    "deadlines, problem",
    [
        (("TBA", "tba"), "not a date this radar can read"),
        (("01/08/2027", "01/08/2027"), "not a date this radar can read"),
        (("2020-01-08", "8 Jan 2020"), "has already passed"),
        (("8 Jan 2027 (abstract), 15 Jan 2027 (full paper)", "2027-01-08"), "more than one date"),
        (("8 Jan 2027",), "only one page with a URL states the deadline"),
    ],
)
def test_only_a_readable_future_deadline_two_sources_agree_on_is_acted_on(engine, deadlines, problem):
    card = _cfp(engine, *deadlines)
    assert card["decision"] == "HOLD", card["reason"]
    assert problem in card["reason"] and card["approval"] is None


def test_a_moved_deadline_replaces_its_calendar_event(engine):
    first = _cfp(engine, "1 Mar 2027", "2027-03-01")
    engine.decide_approval(first["approval"]["id"], "approve")
    moved = _cfp(engine, "15 Mar 2027", "2027-03-15")
    assert moved["decision"] == "ACT" and moved["gate"].get("revision_of")
    result = engine.decide_approval(moved["approval"]["id"], "approve")
    assert result["trace"]["action"]["calendar"]["status"] == "replaced"
    assert result["trace"]["action"]["calendar"]["previous"] == "2027-03-01"
    ics = engine.settings.ics_path.read_bytes().decode("utf-8")
    assert ics.count("BEGIN:VEVENT") == 1 and "20270315" in ics and "20270301" not in ics
    assert all(len(line.encode("utf-8")) <= 75 for line in ics.split("\r\n"))

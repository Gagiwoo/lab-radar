"""Round-four fixes: learning that follows the rejection reason (with preview and undo),
a references.bib that stays valid, traced queue removals, and the second-look slot
that does not depend on the concept list.

No key, no network.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.test_recall_and_holds import _fake_arxiv, _scenario_paper


def _live_act(engine, scenario="uav_agri_act_rejected", arxiv_id="2612.08888"):
    _fake_arxiv(engine, dict(_scenario_paper(scenario), arxiv_id=arxiv_id))
    card = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert card["decision"] == "ACT", card["reason"]
    return engine.store.get_approval(card["approval"]["id"])


# ------------------------------------------------------------ learning from the reason
def test_a_reason_that_names_nothing_teaches_nothing(engine):
    approval = _live_act(engine)
    plan = engine.plan_rejection(approval, "not now")
    assert plan["basis"] == "none" and not plan["weight_changes"] and not plan["negative_terms"]

    engine.decide_approval(approval["id"], "reject", "not now")
    assert engine.store.preferences("uav_rl") == {"weights": {}, "negative_terms": []}


def test_the_preview_is_what_the_rejection_then_does(engine):
    approval = _live_act(engine)
    reason = "Lawnmower coverage with spline fitting is my old paper; the energy-aware angle is not my next one"
    plan = engine.plan_rejection(approval, reason)
    assert engine.store.preferences("uav_rl") == {"weights": {}, "negative_terms": []}, "a preview changes nothing"
    assert [c["concept_id"] for c in plan["weight_changes"]] == ["energy_aware"]
    assert "lawnmower" in plan["negative_terms"] and "spline fitting" in plan["negative_terms"]

    result = engine.decide_approval(approval["id"], "reject", reason)
    prefs = engine.store.preferences("uav_rl")
    assert prefs["weights"] == {"energy_aware": 0.38}
    assert set(prefs["negative_terms"]) == set(plan["negative_terms"])
    assert result["approval"]["learned"]["negative_terms"] == plan["negative_terms"]


def test_a_negated_word_and_a_core_concept_are_not_learned(engine):
    approval = _live_act(engine)
    plan = engine.plan_rejection(approval, "No turn-rate modelling and no learning, so not comparable with multi-UAV planning")
    assert not any(c["concept_id"] in {"turn_rate", "multi_uav_planning"} for c in plan["weight_changes"])
    assert "modelling" not in plan["negative_terms"] and "learning" not in plan["negative_terms"]
    assert "multi_uav_planning" in plan["protected"]
    assert "never lowered" in plan["explanation"]


def test_the_researchers_own_words_never_become_negative_terms(engine):
    approval = _live_act(engine, scenario="uav_lookahead_act")
    plan = engine.plan_rejection(approval, "the lookahead over motion primitives is my own old paper")
    assert "lookahead" not in plan["negative_terms"]
    assert "lookahead" in plan["own_words_kept"] and "own vocabulary" in plan["explanation"]


def test_one_rejection_can_be_undone_alone(engine):
    first = _live_act(engine, arxiv_id="2612.08888")
    engine.decide_approval(first["id"], "reject", "lawnmower patterns are not my topic")
    assert engine.store.preferences("uav_rl")["negative_terms"] == ["lawnmower patterns"]

    result = engine.undo_learning(first["id"])
    assert result["restored"]["negative_terms"] == ["lawnmower patterns"]
    assert engine.store.preferences("uav_rl")["negative_terms"] == []
    assert engine.store.get_approval(first["id"])["learning_undone"]
    assert any(t["kind"] == "learning_undone" for t in engine.tracer.read())
    with pytest.raises(ValueError):
        engine.undo_learning(first["id"])


def test_undo_does_not_overwrite_a_later_change(engine):
    first = _live_act(engine, arxiv_id="2612.08888")
    engine.decide_approval(first["id"], "reject", "the energy-aware angle is not mine")
    assert engine.store.preferences("uav_rl")["weights"]["energy_aware"] == 0.38
    engine.store.update_preferences("uav_rl", {"energy_aware": 0.26}, [])  # a later rejection
    assert engine.store.preferences("uav_rl")["weights"]["energy_aware"] == 0.26

    restored = engine.undo_learning(first["id"])["restored"]
    assert restored["skipped"] == ["energy_aware"], "a later rejection moved it; undo leaves it"
    assert engine.store.preferences("uav_rl")["weights"]["energy_aware"] == 0.26


def test_preview_and_undo_over_http(home, monkeypatch):
    from tests.test_hardening import _client

    _, client = _client(home, monkeypatch)
    client.post("/api/demo", json={"profile": "uav_rl"})
    pending = client.get("/api/approvals?status=pending&profile=uav_rl").json()["approvals"]
    target = pending[0]
    preview = client.post(f"/api/approvals/{target['id']}/reject/preview", json={"reason": "not now"})
    assert preview.status_code == 200 and preview.json()["plan"]["basis"] == "none"

    rejected = next(a for a in client.get("/api/approvals?status=rejected&profile=uav_rl").json()["approvals"])
    undone = client.post(f"/api/approvals/{rejected['id']}/undo-learning")
    assert undone.status_code == 200
    assert undone.json()["preferences"]["weights"] == {"energy_aware": 0.5}
    assert client.post(f"/api/approvals/{rejected['id']}/undo-learning").status_code == 409
    assert client.post(f"/api/approvals/{target['id']}/undo-learning").status_code == 409


# ------------------------------------------------------------------ references.bib
def test_a_pasted_paper_is_a_misc_entry_with_escaped_latex():
    from lab_radar.bibtex import to_bibtex
    from lab_radar.models import Paper

    text = to_bibtex(Paper(arxiv_id="paste:abc123", title="R&D of 50% UAV_s #1", authors=["Ana Lee"]))
    assert text.startswith("@misc{")
    assert "eprint" not in text and "arxiv.org" not in text
    assert r"R\&D of 50\% UAV\_s \#1" in text

    real = to_bibtex(Paper(arxiv_id="2512.01409", title="Real", authors=["Ana Lee"]))
    assert real.startswith("@article{") and "eprint = {2512.01409}" in real


def test_a_clashing_key_gets_a_suffix_and_the_same_paper_is_not_written_twice(engine):
    from lab_radar.bibtex import to_bibtex
    from lab_radar.models import Paper

    def record(title, arxiv_id="2601.00001"):
        paper = Paper(arxiv_id=arxiv_id, title=title, authors=["Ana Lee"], published="2026-01-01")
        return {"artifacts": {"bibtex": to_bibtex(paper)}, "title": title, "demo": False}

    first = engine._append_bibtex(record("Wind Fields for Drones"))
    clash = engine._append_bibtex(record("Wind Fields and Birds", "2601.00002"))  # same author, year and first two words
    again = engine._append_bibtex(record("Wind Fields for Drones"))
    assert first["status"] == "appended" and clash["status"] == "appended"
    assert clash["key"] == first["key"] + "a" and clash["renamed_from"] == first["key"]
    assert again["status"] == "already_present" and again["key"] == first["key"]
    text = engine.settings.bib_path.read_text(encoding="utf-8")
    assert text.count("@article{") == 2


def test_queuing_a_hold_writes_its_bibtex(engine):
    _fake_arxiv(engine, _scenario_paper("uav_mec_judge_hold"))
    card = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert card["decision"] == "HOLD"
    result = engine.resolve_hold(card["action"]["hold_id"], "queue")
    assert result["bibtex"]["status"] == "appended"
    assert result["trace"]["action"]["bibtex"]["key"] in engine.settings.bib_path.read_text(encoding="utf-8")


# ------------------------------------------------------------------ small items
def test_removing_a_queue_item_is_traced(home, monkeypatch):
    from tests.test_hardening import _client

    _, client = _client(home, monkeypatch)
    client.post("/api/demo", json={"profile": "uav_rl"})
    approval = client.get("/api/approvals?status=pending&profile=uav_rl").json()["approvals"][0]
    queue = client.post(f"/api/approvals/{approval['id']}/approve").json()["queue"]
    removed = client.delete(f"/api/queue/{queue[0]['id']}")
    assert removed.status_code == 200 and removed.json()["queue"] == []
    traces = client.get("/api/traces").json()["traces"]
    assert any(t.get("kind") == "queue_removed" for t in traces)
    assert client.delete(f"/api/queue/{queue[0]['id']}").status_code == 404


def test_an_unknown_profile_is_an_error_not_a_silent_default(home, monkeypatch, capsys):
    from lab_radar import cli

    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    assert cli.main(["--home", str(home), "demo", "--profile", "nope"]) == 2
    assert "unknown profile 'nope'" in capsys.readouterr().err


def test_no_stated_constraint_is_never_called_the_same_constraint(engine):
    from lab_radar.judges import heuristic_judgement
    from lab_radar.models import Item
    from lab_radar import scoring

    profile = engine.profile("uav_rl")
    abstract = (
        "We coordinate multiple UAVs for coverage planning in simulation with 15 UAVs and 30 seeds. "
        "Results are reported over four dynamics models."
    )
    item = Item.from_event({"kind": "arxiv_new", "paper": {"arxiv_id": "2612.00042", "title": "Coverage", "abstract": abstract}})
    signals = scoring.compute(profile, item, engine.library(profile), {})
    judgement = heuristic_judgement(profile, item, signals)
    notes = " ".join(row.get("note", "") for row in judgement.comparison)
    assert "Same constraint terms appear in both" not in notes


def test_one_second_look_slot_is_ranked_by_wording_not_concepts(engine, monkeypatch):
    from lab_radar import scoring
    from lab_radar.models import Item

    engine.judges.primary = object()  # any model; selection does not call it
    monkeypatch.setattr(engine.settings, "second_look", 2)
    rows = {  # id: (overlap, lexical)
        "a": (0.30, 0.02),
        "b": (0.28, 0.01),
        "c": (0.27, 0.03),
        "d": (0.05, 0.09),  # the concept list misses it; its wording does not
    }

    def fake(profile, item, library, preferences):
        overlap, lexical = rows[item.item_id]
        return SimpleNamespace(similarity=0.0, excluded=False, overlap=overlap, lexical=lexical)

    monkeypatch.setattr(scoring, "compute", fake)
    items = [
        Item.from_event({"kind": "arxiv_new", "paper": {"arxiv_id": key, "title": key, "abstract": key}})
        for key in rows
    ]
    assert engine._second_look_ids(engine.profile("uav_rl"), items, "live") == {"a", "d"}


def test_a_title_cannot_break_or_inject_into_references_bib(engine):
    from lab_radar.bibtex import parse_bibtex, to_bibtex
    from lab_radar.models import Paper

    hostile = "Closing } early\n@misc{injected, title={x}}"
    text = to_bibtex(Paper(arxiv_id="paste:x1", title=hostile, authors=["A B"]))
    assert text.count("{") == text.count("}")
    assert "\n@misc{injected" not in text
    assert len(parse_bibtex(text)) == 1

    math = to_bibtex(Paper(arxiv_id="2601.00003", title="Bounds on $x_i$ for 50% of R&D", authors=["A B"]))
    assert "$x_i$" in math and r"50\% of R\&D" in math


def test_a_paper_already_in_your_file_under_your_own_key_is_not_added_again(engine):
    from lab_radar.bibtex import to_bibtex
    from lab_radar.models import Paper

    engine.settings.bib_path.write_text(
        "@inproceedings{mykey,\n  booktitle = {Some Conference},\n  title = {Wind Fields for Drones},\n"
        "  eprint = {2601.00009}\n}\n",
        encoding="utf-8",
    )
    paper = Paper(arxiv_id="2601.00009v2", title="Wind fields for drones.", authors=["Ana Lee"])
    result = engine._append_bibtex({"artifacts": {"bibtex": to_bibtex(paper)}, "title": paper.title, "demo": False})
    assert result == {"path": str(engine.settings.bib_path), "key": "mykey", "status": "already_present"}


def test_a_skipped_undo_can_be_retried_once_the_later_one_is_undone(engine):
    first = _live_act(engine, arxiv_id="2612.08888")
    engine.decide_approval(first["id"], "reject", "the energy-aware angle is not mine")
    second = _live_act(engine, scenario="uav_lookahead_act", arxiv_id="2612.07771")
    # a second rejection on the same concept, from a different card
    second["paper_text"] = first["paper_text"]
    second["matched_concepts"] = first["matched_concepts"]
    engine.store.save_approval(second)
    engine.decide_approval(second["id"], "reject", "energy-aware again, not mine")
    weights = lambda: engine.store.preferences("uav_rl")["weights"]["energy_aware"]
    assert weights() == 0.26

    assert engine.undo_learning(first["id"])["restored"]["skipped"] == ["energy_aware"]
    engine.undo_learning(second["id"])
    assert weights() == 0.38
    engine.undo_learning(first["id"])  # retried, now it applies
    assert weights() == 0.5
    with pytest.raises(ValueError):
        engine.undo_learning(first["id"])


def test_negation_skips_only_what_the_paper_itself_lacks(engine):
    approval = _live_act(engine)
    plan = engine.plan_rejection(approval, "no lawnmower please, I never want lawnmower plans")
    assert any("lawnmower" in term for term in plan["negative_terms"])
    plan = engine.plan_rejection(approval, "without learning there is nothing to compare")
    assert not any("learning" in term for term in plan["negative_terms"])


def test_a_concept_the_reason_says_you_want_is_not_lowered(engine):
    approval = _live_act(engine)
    plan = engine.plan_rejection(approval, "energy-aware planning is exactly what I want, but the venue is weak")
    assert plan["weight_changes"] == [] and plan["wanted_kept"] == ["energy_aware"]
    assert "not lowered" in plan["explanation"]


def test_a_minor_revision_of_a_decided_paper_is_quiet_either_way(engine):
    paper = dict(_scenario_paper("uav_agri_act_rejected"), arxiv_id="2612.08888")
    approval = _live_act(engine)
    engine.decide_approval(approval["id"], "reject", "lawnmower patterns are not my topic")

    typo = dict(paper, abstract=paper["abstract"].replace("small fields", "small  fields of crops"))
    _fake_arxiv(engine, typo)
    card = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert card["decision"] == "SILENT_DUPLICATE"
    assert card["gate"]["duplicate"]["type"] == "minor_revision"
    assert "you rejected" in card["reason"]


def test_a_material_revision_of_a_queued_paper_is_shown_again(engine):
    paper = dict(_scenario_paper("uav_lookahead_act"), arxiv_id="2612.06666")
    _fake_arxiv(engine, paper)
    card = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    engine.decide_approval(card["approval"]["id"], "approve")

    rewritten = dict(
        paper,
        abstract=paper["abstract"]
        + " In this version we replace the planner with a learned policy trained by PPO across ten new "
        "wind fields, add hardware flights with six aircraft, and report a new ablation of every component.",
    )
    _fake_arxiv(engine, rewritten)
    again = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert again["gate"].get("revision_of"), again["reason"]
    assert again["decision"] != "SILENT_DUPLICATE"


def test_a_revision_that_reverses_the_result_is_shown_again(engine):
    paper = dict(_scenario_paper("uav_lookahead_act"), arxiv_id="2612.06667")
    _fake_arxiv(engine, paper)
    card = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    engine.decide_approval(card["approval"]["id"], "approve")

    import re as _re
    flipped_text, n = _re.subn(r"\breduces\b", "increases", paper["abstract"], count=1)
    if not n:
        flipped_text = paper["abstract"].replace(" by ", " by no ", 1)
    _fake_arxiv(engine, dict(paper, abstract=flipped_text))
    again = engine.feed(engine.run_live("uav_rl")["run_id"])["items"][0]
    assert again["gate"].get("revision_of", {}).get("flips"), again["reason"]
    assert again["decision"] != "SILENT_DUPLICATE"


def test_a_fragment_or_a_quote_that_drops_a_negation_is_not_evidence():
    from lab_radar.judges import validate_citations

    abstract = (
        "We train a diffusion model on two million protein structures from public databases. "
        "The method does not improve accuracy on the 12.5 km course when wind exceeds ten knots."
    )
    fragment = [{"axis": "Method", "evidence": "We train a diffusion model"}]
    assert validate_citations(fragment, abstract)[1] == 0
    dropped = [{"axis": "Evaluation", "evidence": "improve accuracy on the 12.5 km course when wind exceeds ten knots"}]
    assert validate_citations(dropped, abstract)[1] == 0
    kept = [{"axis": "Evaluation", "evidence": "does not improve accuracy on the 12.5 km course when wind exceeds ten knots"}]
    assert validate_citations(kept, abstract)[1] == 1


def test_two_processes_writing_one_home_lose_nothing(home):
    import subprocess
    import sys
    from pathlib import Path

    script = (
        "import sys; sys.path.insert(0, sys.argv[2]);"
        "from lab_radar.config import Settings; from lab_radar.store import Store;"
        "s = Store(Settings.load(sys.argv[1]));"
        "[s.add_queue({'id': f'q_{sys.argv[3]}_{i}', 'profile_id': 'uav_rl', 'item_id': f'{sys.argv[3]}-{i}', 'title': 't'})"
        " for i in range(40)]"
    )
    src = str(Path(__file__).resolve().parents[1] / "src")
    procs = [subprocess.Popen([sys.executable, "-c", script, str(home), src, tag]) for tag in ("a", "b")]
    assert all(p.wait(timeout=60) == 0 for p in procs)
    from lab_radar.config import Settings
    from lab_radar.store import Store

    assert len(Store(Settings.load(home)).queue("uav_rl")) == 80


def test_a_hostile_id_cannot_shape_the_download_header_and_foreign_hosts_are_refused(home, monkeypatch):
    from tests.test_hardening import _client

    _, client = _client(home, monkeypatch)
    feed = client.post(
        "/api/score",
        json={
            "profile": "uav_rl",
            "title": "Turn-Rate-Constrained Lookahead Planning for Cooperative Multi-UAV Missions",
            "abstract": _scenario_paper("uav_lookahead_act")["abstract"],
            "arxiv_id": 'x"; filename="evil.html',
        },
    ).json()
    approval = feed["items"][0]["approval"]
    assert approval, feed["items"][0]["reason"]
    header = client.get(f"/api/bibtex/{approval['id']}").headers["content-disposition"]
    assert header.count("filename=") == 1 and '"' not in header.split('filename="', 1)[1][:-1]

    assert client.get("/api/health", headers={"host": "rebind.attacker.example"}).status_code == 421
    assert client.get("/api/health", headers={"host": "localhost:8000"}).status_code == 200
    assert client.get("/api/bootstrap?profile=llm_security").json()["profile"]["id"] == "llm_security"
    assert client.get("/api/health").json()["profile"] == "uav_rl", "a GET does not switch the profile"


# ------------------------------------------------------- the human gate in the graph
def test_an_approval_waits_in_a_paused_graph_thread_and_is_resumed_by_the_decision(home, monkeypatch):
    pytest.importorskip("langgraph")
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    engine = RadarEngine(Settings.load(home))
    assert "interrupt/resume" in engine.status()["approval_gate"]
    approval = _live_act(engine)
    thread = engine.approval_thread(approval["id"])
    assert thread["next"] == ["human"]
    assert thread["interrupts"][0]["approval_id"] == approval["id"]

    # a new engine on the same home (a restart, or the dashboard after `watch`) resumes it
    later = RadarEngine(Settings.load(home))
    result = later.decide_approval(approval["id"], "reject", "lawnmower patterns are not my topic")
    assert result["trace"]["approval_gate"]["interrupt"] is True
    assert result["trace"]["approval_gate"]["thread_id"] == approval["id"]
    assert later.approval_thread(approval["id"])["next"] == []
    assert later.approval_thread(approval["id"])["values"]["outcome"]["status"] == "rejected"
    with pytest.raises(ValueError):
        later.decide_approval(approval["id"], "approve")


def test_a_refused_decision_leaves_the_thread_paused(engine):
    pytest.importorskip("langgraph")
    approval = _live_act(engine)
    with pytest.raises(ValueError):
        engine.decide_approval(approval["id"], "reject", "")
    assert engine.approval_thread(approval["id"])["next"] == ["human"]


def test_without_langgraph_the_gate_applies_the_decision_directly(home, monkeypatch):
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.setenv("LAB_RADAR_LANGGRAPH", "0")
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    engine = RadarEngine(Settings.load(home))
    approval = _live_act(engine)
    assert engine.approval_thread(approval["id"]) is None
    result = engine.decide_approval(approval["id"], "approve")
    assert result["trace"]["approval_gate"] == {"orchestrator": "sequential", "interrupt": False}


def test_a_failed_write_changes_nothing_and_the_thread_waits_again(home, monkeypatch):
    pytest.importorskip("langgraph")
    blocked = home / "not-a-file"
    blocked.mkdir()
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.setenv("LAB_RADAR_BIB", str(blocked))
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    engine = RadarEngine(Settings.load(home))
    approval = _live_act(engine)
    with pytest.raises(OSError):
        engine.decide_approval(approval["id"], "approve")
    assert engine.store.queue("uav_rl") == []
    assert engine.store.get_approval(approval["id"])["status"] == "pending"
    assert engine.approval_thread(approval["id"])["next"] == ["human"], "back at the pause, not stuck"

    result = engine.decide_approval(approval["id"], "reject", "lawnmower patterns are not my topic")
    assert result["trace"]["approval_gate"]["interrupt"] is True
    assert engine.store.queue("uav_rl") == []


def test_a_failed_judge_in_the_hold_band_holds_instead_of_letting_the_rule_silence(home, monkeypatch):
    import json as _json
    from pathlib import Path

    from tests.test_scenarios import _FakeClaude, _claude_engine

    case = next(
        c for c in _json.loads((Path(__file__).resolve().parents[1] / "data/eval/uav_rl.json").read_text())["cases"]
        if "Non-Holonomic Ground" in c["title"]
    )
    engine = _claude_engine(home, monkeypatch, _FakeClaude(hallucinate=True))
    card = engine.feed(engine.score_paper("uav_rl", case["title"], case["abstract"])["run_id"])["items"][0]
    assert engine.profile("uav_rl").hold_floor <= card["signals"]["overlap"] < engine.profile("uav_rl").act_threshold
    assert card["decision"] == "HOLD"
    assert card["gate"]["judge_failed"] is True and "held for you rather than silenced" in card["reason"]


def test_a_near_copy_of_your_paper_by_others_is_held_and_your_own_version_is_not(engine):
    own = next(p for p in engine.library(engine.profile("uav_rl")) if p.get("authors"))
    abstract = own["abstract"].replace("We ", "In this work we ", 1)
    other = engine.score_paper("uav_rl", "A New Title", abstract, authors=["Q. Zhang", "R. Patel"])
    card = engine.feed(other["run_id"])["items"][0]
    assert card["decision"] == "HOLD" and card["gate"]["near_copy"]
    assert "near copy" in card["reason"]

    mine = engine.score_paper("uav_rl", "Yet Another Title", abstract, authors=[own["authors"][0]])
    card = engine.feed(mine["run_id"])["items"][0]
    assert card["decision"] == "SILENT_DUPLICATE" and card["gate"]["duplicate"]["shared_authors"]


def test_a_topic_the_reason_says_you_want_is_not_learned_as_a_negative(engine):
    approval = _live_act(engine)
    plan = engine.plan_rejection(approval, "lawnmower coverage is exactly what I want; the spline fitting is not my topic")
    assert not any("lawnmower" in term for term in plan["negative_terms"])
    assert any("lawnmower" in term for term in plan["wanted_terms_kept"])
    assert any("spline" in term for term in plan["negative_terms"])


def test_markup_words_are_never_learned(engine):
    approval = _live_act(engine)
    approval = dict(approval, paper_text=(approval.get("paper_text") or "") + " <img src=x onerror=alert(1)> script")
    plan = engine.plan_rejection(approval, "img src onerror alert script")
    assert not set(plan["negative_terms"]) & {"img", "src", "onerror", "alert", "script"}


def test_more_rejected_topics_in_a_paper_quiet_it_more(engine):
    from lab_radar.models import Item
    from lab_radar.scoring import compute

    profile = engine.profile("uav_rl")
    text = "Lawnmower coverage with spline fitting. Lawnmower coverage of small fields with spline fitting and orchard rows."
    item = Item(kind="paste", item_id="x", title="Lawnmower coverage with spline fitting", text=text)
    library = engine.library(profile)
    scores = [
        compute(profile, item, library, {"weights": {}, "negative_terms": terms}).penalty
        for terms in ([], ["lawnmower"], ["lawnmower", "spline fitting"], ["lawnmower", "spline fitting", "orchard"])
    ]
    assert scores[0] > scores[1] > scores[2] > scores[3]

"""The edges a reviewer pokes at: deleted profiles, damaged state, two processes
writing one trace, repeated feedback, a dead network, and cross-site writes.

No network and no API key are needed.
"""

from __future__ import annotations

import json

import pytest


def _client(home, monkeypatch, **env):
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LAB_RADAR_AUTO_SEED", "0")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    from fastapi.testclient import TestClient

    import app as app_module
    from lab_radar.config import Settings

    # A fresh app on this test's home: the module-level app is shared by every test.
    return app_module, TestClient(app_module.create_app(Settings.load(home)))


def test_deleting_a_profile_takes_its_approvals_and_queue_with_it(engine):
    store = engine.store
    store._write_data(
        "user_profiles.json",
        {"profiles": [{"id": "u_gone", "label": "Gone"}]},
    )
    store.save_approval({"id": "apr_gone", "profile_id": "u_gone", "status": "pending"})
    store.save_approval({"id": "apr_kept", "profile_id": "uav_rl", "status": "pending"})
    store.add_queue({"id": "q_gone", "profile_id": "u_gone", "item_id": "x"})
    store.add_queue({"id": "q_kept", "profile_id": "uav_rl", "item_id": "y"})

    assert store.delete_user_profile("u_gone") is True

    assert [a["id"] for a in store.approvals()] == ["apr_kept"]
    assert [q["id"] for q in store.queue()] == ["q_kept"]


def test_a_damaged_state_file_is_set_aside_not_overwritten(engine, home):
    path = engine.store._path("approvals.json")
    path.write_text("{ this is not json", encoding="utf-8")

    assert engine.store.approvals() == []
    kept = list(path.parent.glob("approvals.json.corrupt-*"))
    assert len(kept) == 1
    assert kept[0].read_text(encoding="utf-8") == "{ this is not json"


def test_two_trace_writers_never_repeat_a_seq(home):
    # The server and a CLI run are two processes with two loggers on one file.
    from lab_radar.tracing import TraceLogger

    path = home / "logs" / "trace.jsonl"
    first, second = TraceLogger(path), TraceLogger(path)
    for index in range(6):
        (first if index % 2 == 0 else second).log({"kind": "probe", "n": index})

    seqs = [json.loads(line)["seq"] for line in path.read_text().splitlines()]
    assert seqs == [1, 2, 3, 4, 5, 6]


def test_each_rejection_lowers_the_weight_again(engine):
    approval = {
        "profile_id": "uav_rl",
        "pref_key": "uav_rl",
        "learning": {"concept_id": "energy_aware"},
    }
    first = engine._learn_from_rejection(dict(approval))
    second = engine._learn_from_rejection(dict(approval))

    assert (first[0]["from"], first[0]["to"]) == (0.5, 0.38)
    assert (second[0]["from"], second[0]["to"]) == (0.38, 0.26)
    assert engine.store.preferences("uav_rl")["weights"]["energy_aware"] == 0.26


def test_scan_with_no_network_prints_a_clean_message(home, monkeypatch, capsys):
    from lab_radar import cli
    from lab_radar.arxiv_client import ArxivError
    from lab_radar.engine import RadarEngine

    def offline(self, *args, **kwargs):
        raise ArxivError("network error: Name or service not known")

    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.setattr(RadarEngine, "run_live", offline)

    assert cli.main(["--home", str(home), "scan", "--profile", "uav_rl"]) == 1
    err = capsys.readouterr().err
    assert "arXiv scan failed" in err and "Traceback" not in err


def test_cross_site_writes_are_refused_and_same_site_ones_pass(home, monkeypatch):
    _, client = _client(home, monkeypatch)

    evil = client.post("/api/demo", json={"profile": "uav_rl"}, headers={"Origin": "https://evil.example"})
    assert evil.status_code == 403

    same = client.post("/api/demo", json={"profile": "uav_rl"}, headers={"Origin": "http://testserver"})
    assert same.status_code == 200
    # curl and the CLI send no Origin at all
    assert client.post("/api/demo", json={"profile": "uav_rl"}).status_code == 200
    # a sandboxed frame or a file:// page sends the opaque origin "null"
    sandboxed = client.post("/api/demo", json={"profile": "uav_rl"}, headers={"Origin": "null"})
    assert sandboxed.status_code == 403


def test_reading_another_profiles_feed_does_not_switch_the_dashboard(home, monkeypatch):
    _, client = _client(home, monkeypatch)
    assert client.post("/api/profile", json={"id": "uav_rl"}).status_code == 200
    other = next(p["id"] for p in client.get("/api/bootstrap").json()["profiles"] if p["id"] != "uav_rl")
    client.get("/api/feed", params={"profile": other})
    assert client.get("/api/bootstrap").json()["profile"]["id"] == "uav_rl"


def test_first_page_load_makes_no_model_call_even_with_a_key(home, monkeypatch):
    from lab_radar import judges

    def no_model(*args, **kwargs):
        raise AssertionError("page load must not call a model")

    monkeypatch.setattr(judges.JudgeChain, "run", no_model)
    _, client = _client(
        home,
        monkeypatch,
        LAB_RADAR_AUTO_SEED="1",
        LAB_RADAR_JUDGE="auto",
        ANTHROPIC_API_KEY="sk-ant-test-key-not-real",
    )
    boot = client.get("/api/bootstrap")
    assert boot.status_code == 200
    assert len(boot.json()["feed"]["items"]) == 6


def test_a_cfp_clash_does_not_flag_an_unrelated_profile(engine):
    run = engine.run_demo("uav_rl")
    card = next(c for c in engine.feed(run["run_id"])["items"] if c["scenario_id"] == "cfp_icuas_conflict")
    other = {p["id"]: p for p in card["cross_profile"]}["llm_security"]

    assert other["overlap"] < engine.profile("llm_security").hold_floor
    assert other["decision"] == "SILENT"


@pytest.mark.parametrize("profile_id", ["uav_rl", "llm_security"])
def test_judge_held_cards_say_so(engine, profile_id):
    run = engine.run_demo(profile_id)
    held = [c for c in engine.feed(run["run_id"])["items"] if c["gate"].get("held_by_judge")]

    assert len(held) == 1
    card = held[0]
    assert card["decision"] == "HOLD" and card["approval"] is None
    assert card["judgement"]["verdict"] == "related"
    assert "collision rule (no model read it)" in card["reason"]


def test_the_trace_log_is_a_hash_chain_that_shows_an_edit(home, monkeypatch, capsys):
    import json

    from lab_radar import cli

    assert cli.main(["--home", str(home), "demo", "--profile", "uav_rl"]) == 0
    assert cli.main(["--home", str(home), "verify"]) == 0
    path = home / "logs" / "traces.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["decision_reason"] = "edited after the fact"
    lines[1] = json.dumps(record, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["--home", str(home), "verify"]) == 1
    assert '"first_bad": 2' in capsys.readouterr().out


def test_stripping_hashes_or_cutting_the_tail_does_not_verify(home, monkeypatch, capsys):
    import json

    from lab_radar import cli

    assert cli.main(["--home", str(home), "demo", "--profile", "uav_rl"]) == 0
    path = home / "logs" / "traces.jsonl"
    original = path.read_text(encoding="utf-8")

    stripped = []
    for line in original.splitlines():
        record = json.loads(line)
        record.pop("hash", None)
        record.pop("prev", None)
        stripped.append(json.dumps(record))
    path.write_text("\n".join(stripped) + "\n", encoding="utf-8")
    assert cli.main(["--home", str(home), "verify"]) == 1

    path.write_text("\n".join(original.splitlines()[:-2]) + "\n", encoding="utf-8")
    assert cli.main(["--home", str(home), "verify"]) == 1
    assert "ends early" in capsys.readouterr().out

    path.write_text("", encoding="utf-8")
    assert cli.main(["--home", str(home), "verify"]) == 1

    # A torn write: the repair path keeps the broken log and starts a chain that names
    # it, so the approvals' traces are still found in the archived file.
    path.write_text(original + '{"torn', encoding="utf-8")
    assert cli.main(["--home", str(home), "verify"]) == 1
    assert cli.main(["--home", str(home), "verify", "--reseal"]) == 0
    assert list((home / "logs").glob("traces.*.broken.jsonl"))


def test_replacing_the_log_and_its_head_together_still_shows(home, monkeypatch, capsys):
    from lab_radar import cli

    assert cli.main(["--home", str(home), "demo", "--profile", "uav_rl"]) == 0
    path = home / "logs" / "traces.jsonl"
    head = home / "logs" / "traces.jsonl.head"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    import json

    forged = json.loads(head.read_text(encoding="utf-8"))
    forged.update(lines=len(lines) - 1, hash=json.loads(lines[-2])["hash"])
    head.write_text(json.dumps(forged), encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["--home", str(home), "verify"]) == 1
    assert "without the key" in capsys.readouterr().out

    path.unlink()
    head.unlink()
    assert cli.main(["--home", str(home), "verify"]) == 1
    out = capsys.readouterr().out
    assert "are not in the log" in out or "rolled back" in out

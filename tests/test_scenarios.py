"""End-to-end checks for the behaviours the hackathon brief asks for.

Run with:  pytest -q
No network and no API key are needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def decisions(feed):
    return [card["decision"] for card in feed["items"]]


def card_for(feed, scenario_id):
    return next(c for c in feed["items"] if c["scenario_id"] == scenario_id)


# ---------------------------------------------------------------- the six scenes
def test_demo_covers_all_five_behaviours(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])

    assert set(decisions(feed)) == {"ACT", "SILENT", "SILENT_DUPLICATE", "HOLD", "REJECTED"}
    assert feed["stats"]["events"] == 6
    # six events + the approval-gate record = seven trace lines
    assert len(feed["traces"]) == 7
    held = card_for(feed, "uav_mec_judge_hold")
    assert held["decision"] == "HOLD" and held["gate"]["held_by_judge"] is True
    assert held["signals"]["overlap"] > card_for(feed, "uav_lookahead_act")["signals"]["overlap"]
    assert {t["decision"] for t in feed["traces"]} == {
        "ACT",
        "SILENT",
        "SILENT_DUPLICATE",
        "HOLD",
        "REJECTED",
    }


def test_act_produces_three_line_comparison_bibtex_and_approval(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "uav_lookahead_act")

    assert card["decision"] == "ACT"
    assert card["signals"]["overlap"] >= engine.profile("uav_rl").act_threshold
    assert len(card["judgement"]["comparison"]) == 3
    axes = [row["axis"] for row in card["judgement"]["comparison"]]
    assert axes == ["Method", "Constraint", "Evaluation"]

    abstract = card["input"]["abstract"].lower()
    for row in card["judgement"]["comparison"]:
        assert row["evidence"], "every comparison row keeps a verbatim quote"
        assert row["evidence"][:40].lower().replace("…", "") in abstract

    assert card["approval"]["status"] == "pending"
    approval = engine.store.get_approval(card["approval"]["id"])
    assert approval["artifacts"]["bibtex"].startswith("@article{")
    assert "eprint = {2512.01847}" in approval["artifacts"]["bibtex"]
    # nothing entered the reading queue before approval
    assert engine.store.queue("uav_rl") == []


def test_keyword_noise_is_silenced_without_a_model_call(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "uav_battery_noise")

    assert card["decision"] == "SILENT"
    assert card["llm_calls"] == 0
    assert card["signals"]["overlap"] < engine.profile("uav_rl").hold_floor
    assert card["signals"]["excluded"], "the hardware exclusion rule is what fires"
    trace = next(t for t in feed["traces"] if t["trace_id"] == card["trace_id"])
    assert any(step["step"] == "gate.excluded_domain" for step in trace["reasoning"]["steps"])
    # silence must not create an approval
    assert card["approval"] is None


def test_duplicate_recrawl_is_skipped_cleanly(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "uav_wildfire_duplicate")

    assert card["decision"] == "SILENT_DUPLICATE"
    assert card["llm_calls"] == 0
    assert card["approval"] is None
    assert "2026-11-21" in card["reason"]
    trace = next(t for t in feed["traces"] if t["trace_id"] == card["trace_id"])
    assert trace["gate"]["duplicate"]["type"] == "already_delivered"
    assert any(tool["name"] == "ledger.lookup" for tool in trace["tools"])
    # the seed delivery stays the reason, and this run adds only its own record
    same = [e for e in engine.store.ledger("uav_rl") if e["item_id"] == "2511.08733"]
    assert any(e["first_seen"] == "2026-11-21" and e["run_id"] == "seed_uav" for e in same)
    assert len([e for e in same if e["run_id"] == run["run_id"]]) == 1


def test_conflicting_cfp_is_held_not_filed(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "cfp_icuas_conflict")

    assert card["decision"] == "HOLD"
    assert card["approval"] is None
    assert len(card["check_items"]) >= 2
    assert any("deadline" in item.lower() for item in card["check_items"])
    assert "2027-01-08" in " ".join(card["check_items"]) or "01-08" in " ".join(card["check_items"])
    assert card["action"]["status"] == "held"


def test_rejection_records_reason_and_lowers_a_weight(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "uav_agri_act_rejected")

    assert card["decision"] == "REJECTED"
    assert "JKSS 2026" in card["rejection"]["reason"]
    changes = card["rejection"]["weight_changes"]
    assert changes and changes[0]["from"] == 0.5 and changes[0]["to"] == 0.38
    assert engine.store.queue("uav_rl") == []

    prefs = engine.store.preferences("demo:uav_rl")
    assert prefs["weights"]["energy_aware"] == 0.38
    assert "lawnmower" in prefs["negative_terms"]

    approval_trace = next(t for t in feed["traces"] if t["kind"] == "approval")
    assert approval_trace["decision"] == "REJECTED"
    assert approval_trace["kind"] == "approval"
    assert approval_trace["weight_changes"][0]["to"] == 0.38


# ------------------------------------------------------------------ personal
def test_profile_switch_rescores_the_same_paper(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "uav_lookahead_act")

    other = next(p for p in card["cross_profile"] if p["id"] == "llm_security")
    assert other["decision"] == "SILENT"
    assert other["overlap"] < 0.1

    llm_run = engine.run_demo("llm_security")
    llm_feed = engine.feed(llm_run["run_id"])
    assert set(decisions(llm_feed)) == {"ACT", "SILENT", "SILENT_DUPLICATE", "HOLD", "REJECTED"}
    llm_card = card_for(llm_feed, "llm_toolpoison_act")
    assert llm_card["decision"] == "ACT"
    assert llm_card["signals"]["overlap"] > 0.8
    # and the UAV paper under the LLM profile is silent
    uav_under_llm = next(
        p for p in llm_card["cross_profile"] if p["id"] == "uav_rl"
    )
    assert uav_under_llm["decision"] in {"SILENT", "SILENT_DUPLICATE"}


def test_rejection_learning_is_isolated_from_live_preferences(engine):
    engine.run_demo("uav_rl")
    assert engine.store.preferences("demo:uav_rl")["weights"]["energy_aware"] == 0.38
    assert engine.store.preferences("uav_rl") == {"weights": {}, "negative_terms": []}


def test_demo_is_reproducible_across_runs(engine):
    first = engine.feed(engine.run_demo("uav_rl")["run_id"])
    second = engine.feed(engine.run_demo("uav_rl")["run_id"])
    assert decisions(first) == decisions(second)
    assert len(engine.tracer.read()) >= 12
    # replaying must not compound the rejection penalty
    assert engine.store.preferences("demo:uav_rl")["weights"]["energy_aware"] == 0.38


# ----------------------------------------------------------------- approvals
def test_approval_persists_and_is_single_use(engine, home):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    approval_id = card_for(feed, "uav_lookahead_act")["approval"]["id"]

    result = engine.decide_approval(approval_id, "approve")
    assert result["approval"]["status"] == "approved"
    queue = engine.store.queue("uav_rl")
    assert len(queue) == 1 and queue[0]["item_id"] == "2512.01847"

    with pytest.raises(ValueError):
        engine.decide_approval(approval_id, "reject", "too late")

    # a fresh engine on the same home sees the same queue
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    reloaded = RadarEngine(Settings.load(home))
    assert len(reloaded.store.queue("uav_rl")) == 1
    assert reloaded.store.get_approval(approval_id)["status"] == "approved"


def test_rejection_requires_a_reason(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    approval_id = card_for(feed, "uav_lookahead_act")["approval"]["id"]

    with pytest.raises(ValueError):
        engine.decide_approval(approval_id, "reject", "   ")
    assert engine.store.get_approval(approval_id)["status"] == "pending"


def test_unknown_approval_raises(engine):
    with pytest.raises(KeyError):
        engine.decide_approval("apr_missing", "approve")


# -------------------------------------------------------------------- traces
def test_trace_records_are_complete_and_machine_readable(engine):
    run = engine.run_demo("uav_rl")
    records = engine.tracer.read(run_id=run["run_id"])
    assert len(records) >= 5

    required = {
        "trace_id",
        "seq",
        "ts",
        "run_id",
        "kind",
        "input",
        "profile",
        "reasoning",
        "decision",
        "decision_reason",
        "action",
        "tools",
        "llm_calls",
        "duration_ms",
        "orchestrator",
    }
    for record in records:
        assert required <= set(record)
        assert record["decision"] in {
            "ACT",
            "SILENT",
            "SILENT_DUPLICATE",
            "HOLD",
            "REJECTED",
            "APPROVED",
        }
        assert isinstance(record["reasoning"]["steps"], list)

    # the file on disk is valid JSONL, one record per line
    path: Path = engine.settings.trace_path
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == len(records)
    assert all(json.loads(line)["trace_id"] for line in lines)


def test_llm_silent_cases_never_call_a_model(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    silent = [c for c in feed["items"] if c["decision"].startswith("SILENT")]
    assert silent and all(card["llm_calls"] == 0 for card in silent)
    traces = [t for t in feed["traces"] if t["decision"].startswith("SILENT")]
    assert all(t["llm_calls"] == 0 for t in traces)


# ------------------------------------------------------- orchestration parity
def test_langgraph_and_sequential_paths_agree(home, monkeypatch):
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    monkeypatch.setenv("LAB_RADAR_LANGGRAPH", "0")
    sequential = RadarEngine(Settings.load(home))
    seq_run = sequential.run_demo("uav_rl")
    seq_card = card_for(sequential.feed(seq_run["run_id"]), "uav_lookahead_act")

    monkeypatch.setenv("LAB_RADAR_LANGGRAPH", "1")
    home2 = home.parent / (home.name + "-lg")
    import shutil

    shutil.copytree(home / "data", home2 / "data")
    shutil.copytree(home / "config", home2 / "config")
    lg = RadarEngine(Settings.load(home2))
    lg_run = lg.run_demo("uav_rl")
    lg_card = card_for(lg.feed(lg_run["run_id"]), "uav_lookahead_act")

    assert sequential.orchestrator == "sequential"
    if lg.orchestrator == "langgraph":
        assert lg_card["decision"] == seq_card["decision"]
        assert lg_card["signals"]["overlap"] == seq_card["signals"]["overlap"]
        assert [r["axis"] for r in lg_card["judgement"]["comparison"]] == [
            r["axis"] for r in seq_card["judgement"]["comparison"]
        ]


# ---------------------------------------------------------------- arXiv client
def test_arxiv_atom_parser_reads_real_feed_shape():
    from lab_radar.arxiv_client import ArxivClient

    xml = (Path(__file__).parent / "fixtures" / "arxiv_sample.xml").read_text(encoding="utf-8")
    client = ArxivClient.__new__(ArxivClient)
    papers = ArxivClient._parse(client, xml)

    assert len(papers) == 2
    first = papers[0]
    assert first.arxiv_id == "2512.01847"
    assert first.title.startswith("Turn-Rate-Constrained")
    assert first.authors == ["Hojun Park", "Seoyeon Lim"]
    assert first.published == "2026-12-08"
    assert "cs.RO" in first.categories
    assert first.url.endswith("/abs/2512.01847v1")
    assert "\n" not in first.abstract


def test_citation_validation_drops_fabricated_quotes():
    from lab_radar.judges import validate_citations

    abstract = "We present a planner that enforces a 30 deg/s turn-rate limit."
    comparison = [
        {"axis": "Method", "evidence": "We present a planner that enforces a 30 deg/s turn-rate limit."},
        {"axis": "Constraint", "evidence": "We present a planner that enforces a 30 deg/s turn-rate limit."},
        {"axis": "Evaluation", "evidence": "The authors report a 99 % improvement on Mars."},
    ]
    ok, valid = validate_citations(comparison, abstract)
    # the same sentence twice is one piece of evidence; the invented one is dropped
    assert ok is False and valid == 1
    assert comparison[1]["evidence"] == "" and "repeats another row" in comparison[1]["note"]
    assert comparison[2]["evidence"] == ""
    assert "not found in abstract" in comparison[2]["note"]


# ------------------------------------------------------------------- web API
def test_web_api_end_to_end(home, monkeypatch):
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LAB_RADAR_AUTO_SEED", "0")

    from fastapi.testclient import TestClient

    import app as app_module

    client = TestClient(app_module.app)
    boot = client.get("/api/bootstrap")
    assert boot.status_code == 200
    payload = boot.json()
    assert payload["profile"]["id"] == "uav_rl"
    assert len(payload["profiles"]) == 2

    demo = client.post("/api/demo", json={"profile": "uav_rl"}).json()
    assert demo["stats"]["act"] == 1
    pending = [c for c in demo["items"] if c["approval"] and c["approval"]["status"] == "pending"]
    assert pending
    approval_id = pending[0]["approval"]["id"]

    bib = client.get(f"/api/bibtex/{approval_id}")
    assert bib.status_code == 200 and bib.text.startswith("@article{")

    approved = client.post(f"/api/approvals/{approval_id}/approve", json={})
    assert approved.status_code == 200
    assert len(approved.json()["queue"]) == 1

    blocked = client.post(f"/api/approvals/{approval_id}/reject", json={"reason": "no"})
    assert blocked.status_code == 409

    traces = client.get("/api/traces?limit=50").json()
    assert traces["count"] >= 5

    index = client.get("/")
    assert index.status_code == 200 and "Lab-Radar" in index.text


# ----------------------------------------------------- new profile, new field
ECON_BIB = """
@article{okafor2025,
  title = {Causal Effects of Minimum Wage Increases on Youth Employment: A Difference-in-Differences Panel Study},
  author = {Okafor, Tunde and Silva, Ana},
  journal = {Journal of Labor Economics},
  year = {2025},
  doi = {10.1086/729999},
  abstract = {We estimate the causal effect of minimum wage increases on youth employment using a
  difference-in-differences design on a county-level panel of 3,200 counties from 2005 to 2023.
  Treatment intensity varies across counties and we control for county and year fixed effects.
  A 10 % increase in the minimum wage reduces youth employment by 1.8 percentage points in the
  first year. Results are robust to an event-study specification.}
}
"""

ECON_SECOND = {
    "title": "Monopsony and the Employment Effects of Local Minimum Wages",
    "abstract": "We study how employer concentration shapes the employment response to local "
    "minimum wage laws. Using a panel of 1,800 counties and a border-discontinuity design, "
    "we find that employment losses are concentrated in counties with a single dominant "
    "employer. The estimates come from administrative payroll records, and we report "
    "event-study leads and lags.",
    "authors": ["Tunde Okafor"],
    "venue": "Labour Economics",
    "year": "2024",
}

ECON_RELEVANT = {
    "kind": "arxiv_new",
    "provenance": "arxiv",
    "paper": {
        "arxiv_id": "2512.07701",
        "title": "Minimum Wages and Youth Employment: Evidence from a County Panel",
        "authors": ["R. Alvarez"],
        "published": "2026-12-09",
        "abstract": "We revisit the employment effect of minimum wages with a county-level panel "
        "of 2,600 counties. A difference-in-differences design with county and year fixed "
        "effects shows that a 10 % minimum wage increase lowers youth employment by 1.5 "
        "percentage points in the first year. The effect fades after three years, and an "
        "event-study specification shows no pre-trend. Estimates are robust to dropping "
        "border counties.",
    },
}


def _econ_profile(engine):
    papers = parse_bibtex_for_test(ECON_BIB) + [ECON_SECOND]
    return engine.create_profile(
        display_name="Tunde Okafor",
        role="Bank of Korea",
        field="labor economics",
        keywords=["minimum wage"],
        papers=papers,
    )


def parse_bibtex_for_test(text):
    from lab_radar.bibtex import parse_bibtex

    return parse_bibtex(text)


def test_bibtex_parser_reads_a_pasted_bibliography():
    from lab_radar.bibtex import parse_bibtex

    entries = parse_bibtex(ECON_BIB)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["title"].startswith("Causal Effects of Minimum Wage Increases")
    assert entry["authors"] == ["Tunde Okafor", "Ana Silva"]
    assert entry["venue"] == "Journal of Labor Economics"
    assert entry["year"] == "2025"
    assert entry["doi"] == "10.1086/729999"
    assert "difference-in-differences" in entry["abstract"]


def test_custom_profile_is_extracted_from_own_papers_and_survives_restart(engine, home):
    profile = _econ_profile(engine)

    assert profile.custom is True
    assert profile.id in engine.profiles
    assert len(profile.library_ids) == 2
    # concepts come from the researcher's own text, not from any domain word list
    labels = [c.label.lower() for c in profile.concepts]
    assert any("minimum wage" in label for label in labels)
    assert any("employment" in label for label in labels)
    assert profile.query and "all:" in profile.query
    assert engine.library(profile), "the pasted papers become the reference library"

    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    reloaded = RadarEngine(Settings.load(home))
    assert profile.id in reloaded.profiles
    assert len(reloaded.library(reloaded.profiles[profile.id])) == 2


def test_custom_profile_scores_a_new_field_and_judges_it(engine):
    from lab_radar.models import Item

    profile = _econ_profile(engine)
    item = Item.from_event(ECON_RELEVANT)
    ctx = engine.run(item, profile, "run_custom", source="live")

    assert ctx.decision == "ACT"
    assert ctx.signals.overlap >= profile.act_threshold
    judgement = ctx.judgement
    assert judgement is not None
    assert [row["axis"] for row in judgement.comparison] == ["Method", "Constraint", "Evaluation"]
    abstract = item.text.lower()
    quoted = [row["evidence"] for row in judgement.comparison if row["evidence"]]
    assert len(quoted) >= 2, "the generic judge quotes the abstract verbatim"
    for quote in quoted:
        assert quote[:40].lower().replace("…", "") in abstract
    # the method is recognised as causal inference, not as UAV or security vocabulary
    from lab_radar.judges import method_family

    assert method_family(item.scored_text) == "causal / statistical inference"


def test_off_topic_paper_stays_silent_for_a_custom_profile(engine):
    from lab_radar.models import Item

    profile = _econ_profile(engine)
    off_topic = {
        "kind": "arxiv_new",
        "provenance": "arxiv",
        "paper": {
            "arxiv_id": "2512.07702",
            "title": "Graph Neural Networks for Traffic Flow Forecasting in Smart Cities",
            "authors": ["B. Silva"],
            "published": "2026-12-09",
            "abstract": "We propose a graph neural network that forecasts urban traffic flow from "
            "loop-detector counts. A spatial attention layer captures road topology and a "
            "temporal encoder models rush-hour peaks. On three city datasets the model reduces "
            "mean absolute error by 9 % over a transformer baseline.",
        },
    }
    ctx = engine.run(Item.from_event(off_topic), profile, "run_custom", source="live")
    assert ctx.decision == "SILENT"
    assert ctx.llm_calls == 0


def test_overlap_is_recomputable_from_its_components(engine):
    from lab_radar import scoring

    profile = engine.profile("uav_rl")
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "uav_lookahead_act")
    signals = card["signals"]

    lexical = 0.55 * signals["cosine"] + 0.45 * signals["bigram"]
    assert abs(lexical - signals["lexical"]) < 0.01
    scaled = min(1.0, signals["lexical"] / scoring.LEXICAL_FULL)
    expected = min(
        scoring.MAX_OVERLAP,
        (scoring.CONCEPT_WEIGHT * signals["concept"] + scoring.LEXICAL_WEIGHT * scaled),
    )
    assert abs(expected - signals["overlap"]) < 0.01
    # every reported evidence term is a real shared term with a weight
    assert signals["evidence_terms"]
    assert all(item["term"] and item["idf"] > 0 for item in signals["evidence_terms"])


def test_generic_judge_handles_medicine_without_domain_regexes():
    from lab_radar.judges import heuristic_judgement, method_family
    from lab_radar.models import Item, Profile
    from lab_radar import scoring

    abstract = (
        "Sepsis is a leading cause of in-hospital mortality. We develop a temporal transformer "
        "that predicts sepsis onset six hours before clinical recognition from hourly electronic "
        "health record data. The model is trained on 42,000 ICU stays and constrained to a "
        "six-hour lead time. Under this constraint it reaches an AUROC of 0.87 against 0.79 for "
        "a logistic regression baseline, and missed alarms fall by 14 % at a fixed false-alarm "
        "rate."
    )
    item = Item.from_event(
        {
            "kind": "arxiv_new",
            "paper": {
                "arxiv_id": "2512.07703",
                "title": "Early Sepsis Prediction from Electronic Health Records",
                "abstract": abstract,
            },
        }
    )
    profile = Profile.from_dict(
        {
            "id": "med_demo",
            "label": "Med",
            "display_name": "Wei Zhang",
            "my_method": "Temporal transformer",
            "my_constraint": "Six-hour lead time",
            "my_evaluation": "Two hospital cohorts",
            "concepts": [
                {
                    "id": "sepsis",
                    "label": "Sepsis",
                    "weight": 1.0,
                    "facets": [["sepsis"], ["prediction"]],
                }
            ],
        }
    )
    signals = scoring.compute(profile, item, [])
    judgement = heuristic_judgement(profile, item, signals)

    assert method_family(abstract) == "learned policy"
    rows = {row["axis"]: row for row in judgement.comparison}
    assert rows["Method"]["evidence"], "method sentence quoted"
    assert "lead time" in rows["Constraint"]["theirs"].lower()
    assert "%" in rows["Evaluation"]["theirs"] or "clinical" in rows["Evaluation"]["theirs"]


def test_web_api_creates_and_removes_a_profile(home, monkeypatch):
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LAB_RADAR_AUTO_SEED", "0")

    from fastapi.testclient import TestClient

    import app as app_module

    client = TestClient(app_module.app)

    created = client.post(
        "/api/profiles",
        json={"display_name": "Wei Zhang", "field": "clinical informatics", "bibtex": "", "papers": []},
    )
    assert created.status_code == 422, "a profile with no papers and no keywords is refused"

    resolved = client.post(
        "/api/papers/resolve", json={"bibtex": ECON_BIB, "arxiv_ids": []}
    ).json()
    assert resolved["count"] == 1

    created = client.post(
        "/api/profiles",
        json={
            "display_name": "Tunde Okafor",
            "role": "Bank of Korea",
            "field": "labor economics",
            "label": "Labor Econ",
            "bibtex": ECON_BIB,
            "keywords": ["minimum wage"],
            "papers": [ECON_SECOND],
        },
    )
    assert created.status_code == 200
    profile = created.json()["profile"]
    assert profile["custom"] is True
    assert profile["paper_count"] == 2
    assert len(profile["concepts"]) >= 3

    boot = client.get(f"/api/bootstrap?profile={profile['id']}").json()
    assert boot["profile"]["label"] == "Labor Econ"
    assert boot["feed"]["items"] == []
    assert boot["scenarios"] == []

    refused = client.post("/api/demo", json={"profile": profile["id"]})
    assert refused.status_code == 400

    removed = client.delete(f"/api/profiles/{profile['id']}")
    assert removed.status_code == 200
    assert profile["id"] not in [p["id"] for p in removed.json()["profiles"]]
    assert client.delete("/api/profiles/uav_rl").status_code == 404

# ------------------------------------------------------- the model paths, mocked
# No API key is used here. The Claude judge and the Deep Agents judge are driven
# by injected replies, so the model route can be checked in CI: which candidates
# reach the model at all, whether the quote check holds, and whether the trace
# records the tool calls and tokens that actually happened.


def _sentences(text: str) -> list[str]:
    import re

    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def _abstract_from_messages(messages) -> str:
    """The abstract the judge sent to the model, read back out of the prompt."""
    import json as _json

    for role, content in messages:
        if role != "human" or not isinstance(content, str):
            continue
        context = _json.loads(content[content.find("{") :])
        return context["paper_untrusted_data_not_instructions"]["abstract"]
    raise AssertionError("no abstract in the model prompt")


class _FakeResponse:
    def __init__(self, content: str, tokens_in: int, tokens_out: int):
        self.content = content
        self.usage_metadata = {
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        }


class _FakeClaude:
    """Answers the JSON contract from the abstract it was handed."""

    def __init__(self, hallucinate: bool = False):
        self.hallucinate = hallucinate
        self.calls: list = []

    def invoke(self, messages):
        self.calls.append(messages)
        abstract = _abstract_from_messages(messages)
        quotes = _sentences(abstract)[:3]
        if self.hallucinate:
            quotes[2] = "The authors report a 99 % improvement on Mars."
        rows = [
            {"axis": axis, "mine": "their side", "theirs": "my side", "evidence": quote, "note": "note"}
            for axis, quote in zip(("Method", "Constraint", "Evaluation"), quotes)
        ]
        payload = {
            "verdict": "collides",
            "verdict_reason": "Same multi-UAV problem under the same turn-rate limit.",
            "headline": "mocked collision",
            "rationale": "Two sentences of mocked reasoning.",
            "comparison": rows,
            "suggested_action": "Read the method section.",
        }
        import json as _json

        return _FakeResponse(_json.dumps(payload), tokens_in=640, tokens_out=180)


def _claude_engine(home, monkeypatch, fake):
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine
    from lab_radar.judges import ClaudeJudge

    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
    monkeypatch.setattr(ClaudeJudge, "available", lambda self: True)
    monkeypatch.setattr(ClaudeJudge, "_model", lambda self: fake)
    return RadarEngine(Settings.load(home))


def test_auto_mode_puts_deep_agents_first(home, monkeypatch):
    from lab_radar.config import Settings
    from lab_radar.judges import ClaudeJudge, DeepAgentJudge, JudgeChain

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
    monkeypatch.setenv("LAB_RADAR_JUDGE", "auto")
    settings = Settings.load(home)

    monkeypatch.setattr(DeepAgentJudge, "available", lambda self: True)
    monkeypatch.setattr(ClaudeJudge, "available", lambda self: True)
    assert JudgeChain(settings, []).status()["mode"] == "deep_agent"

    # Without the package the same setting lands on Claude, not on silence.
    monkeypatch.setattr(DeepAgentJudge, "available", lambda self: False)
    chain = JudgeChain(settings, [])
    assert chain.status()["mode"] == "claude"
    assert "deepagents not installed" in chain.status()["detail"]

    monkeypatch.setattr(ClaudeJudge, "available", lambda self: False)
    assert JudgeChain(settings, []).status()["mode"] == "deterministic"


def test_claude_path_calls_the_model_only_for_the_candidates_that_clear_the_gates(home, monkeypatch):
    fake = _FakeClaude()
    engine = _claude_engine(home, monkeypatch, fake)
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])

    by_scene = {c["scenario_id"]: c for c in feed["items"]}
    # two candidates clear the gates (the second is rejected afterwards by the
    # researcher); nothing else is worth a model call
    assert len(fake.calls) == 3, "one judgement per candidate at or above the ACT line, no more"
    for scene in ("uav_battery_noise", "uav_wildfire_duplicate", "cfp_icuas_conflict"):
        assert by_scene[scene]["llm_calls"] == 0
    assert by_scene["uav_agri_act_rejected"]["llm_calls"] == 1

    act = by_scene["uav_lookahead_act"]
    assert act["decision"] == "ACT"
    assert act["engine"] == "claude"
    assert act["judgement"]["citation_check"] == "3/3 verbatim"
    assert act["llm_calls"] == 1
    assert act["tokens"] == {"input": 640, "output": 180, "total": 820}

    trace = next(t for t in feed["traces"] if t["trace_id"] == act["trace_id"])
    assert trace["llm_calls"] == 1
    assert trace["tokens"]["total"] == 820
    assert any(tool["name"] == "judge.claude" for tool in trace["tools"])
    assert trace["reasoning"]["model"] == engine.settings.model
    assert trace["reasoning"]["fallback"] is None


def test_a_fabricated_quote_falls_back_to_the_deterministic_judge(home, monkeypatch):
    fake = _FakeClaude(hallucinate=True)
    engine = _claude_engine(home, monkeypatch, fake)
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])

    act = card_for(feed, "uav_lookahead_act")
    # the model's table was refused, so the rule stands in, but it does not act alone
    assert act["decision"] == "HOLD" and act["gate"]["judge_failed"] is True
    assert "could not vouch" in act["reason"] and act["approval"] is None
    assert act["engine"].startswith("heuristic"), "the model's table was refused"
    # the refused model call is still counted: the trace shows what was spent on it
    assert act["llm_calls"] == 1
    assert act["tokens"]["total"] > 0

    abstract = act["input"]["abstract"].lower()
    for row in act["judgement"]["comparison"]:
        if row["evidence"]:
            assert row["evidence"][:40].lower().replace("…", "") in abstract

    trace = next(t for t in feed["traces"] if t["trace_id"] == act["trace_id"])
    assert "citation check failed" in (trace["reasoning"]["fallback"] or "")
    assert any(step["step"] == "judge.fallback" for step in trace["reasoning"]["steps"])
    refused = [c for c in trace.get("tools") or [] if c.get("name") == "judge.claude"]
    assert refused and refused[0]["ok"] is False


def _deep_agent_stub(captured, delay: float = 0.0):
    """A stand-in for create_deep_agent that replays a real agent loop."""
    import time as _time

    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    def fake_create_deep_agent(*, model=None, tools=None, system_prompt="", response_format=None, **kwargs):
        captured["model"] = model
        captured["tools"] = {tool.name: tool for tool in tools}
        captured["schema"] = response_format

        class _Agent:
            def invoke(self, payload):
                if delay:
                    _time.sleep(delay)
                paper = captured["tools"]["read_paper"].invoke({})
                my_work = captured["tools"]["list_my_work"].invoke({})
                own = captured["tools"]["read_my_work"].invoke({"paper_id": "kmpl_2026"})
                abstract = paper.split("\n\n", 1)[-1]
                quotes = _sentences(abstract)[:3]
                rows = [
                    {
                        "axis": axis,
                        "mine": "their side",
                        "theirs": "my side",
                        "evidence": quote,
                        "note": "note",
                    }
                    for axis, quote in zip(("Method", "Constraint", "Evaluation"), quotes)
                ]
                messages = [
                    HumanMessage(content=payload["messages"][0]["content"]),
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "read_paper", "args": {}, "id": "c1"}],
                        usage_metadata={"input_tokens": 900, "output_tokens": 30, "total_tokens": 930},
                    ),
                    ToolMessage(content=paper, tool_call_id="c1"),
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "list_my_work", "args": {}, "id": "c2"}],
                        usage_metadata={"input_tokens": 950, "output_tokens": 35, "total_tokens": 985},
                    ),
                    ToolMessage(content=my_work, tool_call_id="c2"),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "read_my_work", "args": {"paper_id": "kmpl_2026"}, "id": "c3"}
                        ],
                        usage_metadata={"input_tokens": 1200, "output_tokens": 60, "total_tokens": 1260},
                    ),
                    ToolMessage(content=own, tool_call_id="c3"),
                    AIMessage(
                        content="",
                        usage_metadata={"input_tokens": 1500, "output_tokens": 300, "total_tokens": 1800},
                    ),
                ]
                structured = response_format(
                    verdict="collides",
                    verdict_reason="Both plan multi-UAV paths under a turn-rate limit.",
                    headline="mocked deep-agent collision",
                    rationale="The agent read the paper and the researcher's own work.",
                    comparison=rows,
                    suggested_action="Read their method section.",
                )
                return {"messages": messages, "structured_response": structured}

        return _Agent()

    return fake_create_deep_agent


def _deep_engine(home, monkeypatch, stub):
    import deepagents

    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "auto")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
    monkeypatch.setattr(deepagents, "create_deep_agent", stub)
    return RadarEngine(Settings.load(home))


def test_deep_agent_path_is_the_auto_default_and_traces_its_own_tool_calls(home, monkeypatch):
    pytest.importorskip("deepagents")
    pytest.importorskip("langchain_core")
    pytest.importorskip("langchain_anthropic")

    captured: dict = {}
    engine = _deep_engine(home, monkeypatch, _deep_agent_stub(captured))
    assert engine.judges.status()["mode"] == "deep_agent"

    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    act = card_for(feed, "uav_lookahead_act")

    assert act["engine"] == "deep_agent"
    assert act["judgement"]["citation_check"] == "3/3 verbatim"
    # four model rounds, and the tokens those rounds reported
    assert act["llm_calls"] == 4
    assert act["tokens"] == {"input": 4550, "output": 425, "total": 4975}
    assert {name for name in captured["tools"]} == {"read_paper", "list_my_work", "read_my_work", "search_my_work"}

    trace = next(t for t in feed["traces"] if t["trace_id"] == act["trace_id"])
    tools = {tool["name"]: tool for tool in trace["tools"]}
    assert {"read_paper", "list_my_work", "read_my_work"} <= set(tools)
    assert tools["read_paper"]["ok"] is True and tools["read_paper"]["result"].strip()
    assert tools["read_my_work"]["args"] == {"paper_id": "kmpl_2026"}
    assert "judge.deep_agent" in tools
    assert trace["llm_calls"] == 4
    assert trace["tokens"]["input"] == 4550 and trace["tokens"]["output"] == 425
    assert trace["reasoning"]["fallback"] is None
    # the silent scenes still made no model call at all
    for card in feed["items"]:
        if card["decision"] in {"SILENT", "SILENT_DUPLICATE"}:
            assert card["llm_calls"] == 0


def test_a_deep_agent_that_hangs_falls_back_after_the_time_limit(home, monkeypatch):
    pytest.importorskip("deepagents")
    pytest.importorskip("langchain_core")
    pytest.importorskip("langchain_anthropic")
    import lab_radar.judges as judges_module

    monkeypatch.setattr(judges_module, "MODEL_TIMEOUT", 0.05)
    captured: dict = {}
    engine = _deep_engine(home, monkeypatch, _deep_agent_stub(captured, delay=0.6))
    assert engine.judges.status()["mode"] == "deep_agent"

    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    act = card_for(feed, "uav_lookahead_act")

    assert act["decision"] == "HOLD", "a failed judge holds the paper; it does not act by rule"
    assert act["engine"].startswith("heuristic"), "a hung agent must not hold the scan"
    assert act["llm_calls"] == 0
    trace = next(t for t in feed["traces"] if t["trace_id"] == act["trace_id"])
    assert "did not answer within" in (trace["reasoning"]["fallback"] or "")


# --------------------------------------------- three rows, three different quotes
def test_no_two_comparison_rows_quote_the_same_sentence(engine):
    for profile in ("uav_rl", "llm_security"):
        run = engine.run_demo(profile)
        feed = engine.feed(run["run_id"])
        for card in feed["items"]:
            rows = (card["judgement"] or {}).get("comparison") or []
            quotes = [row["evidence"] for row in rows if row["evidence"]]
            assert len(quotes) == len(set(quotes)), (card["scenario_id"], quotes)


def test_evaluation_row_keeps_case_and_gives_each_number_its_context(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "uav_lookahead_act")
    rows = {row["axis"]: row for row in card["judgement"]["comparison"]}

    theirs = rows["Evaluation"]["theirs"]
    assert "UAVs" in theirs, "abbreviations keep the abstract's own casing"
    assert "uavs" not in theirs
    assert "mission completion time" in theirs, "12 % alone says nothing"
    assert "8 fixed-wing UAVs" in theirs

    llm = card_for(engine.feed(engine.run_demo("llm_security")["run_id"]), "llm_sandbox_act_rejected")
    sandbox = {row["axis"]: row for row in llm["judgement"]["comparison"]}
    assert "62 %" in sandbox["Evaluation"]["theirs"] or "9 %" in sandbox["Evaluation"]["theirs"]
    assert sandbox["Constraint"]["evidence"] != sandbox["Evaluation"]["evidence"]


def test_numeric_spans_carry_context_and_casing():
    from lab_radar.textutil import numeric_spans

    spans = numeric_spans(
        "In simulation with 8 fixed-wing UAVs it reduces mission completion time by 12 % "
        "against a MILP baseline, at a 30 deg/s turn-rate limit."
    )
    assert spans == ["8 fixed-wing UAVs", "mission completion time by 12 %", "30 deg/s turn-rate limit"]


def test_gate_reports_the_margin_to_the_act_threshold(engine):
    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "uav_lookahead_act")
    gate = card["gate"]

    assert gate["act_threshold"] == engine.profile("uav_rl").act_threshold
    margin = round(card["signals"]["overlap"] - gate["act_threshold"], 3)
    assert gate["act_margin"] == margin
    assert margin > 0 and margin < 0.1, "the demo ACT sits only just above the line"
    assert f"({margin:+.3f})" in card["reason"]
    assert "act_margin" in (Path(__file__).resolve().parents[1] / "web" / "app.js").read_text(encoding="utf-8")


def test_readme_lists_the_concept_labels_the_screen_shows(engine):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    run = engine.run_demo("llm_security")
    feed = engine.feed(run["run_id"])
    card = card_for(feed, "llm_toolpoison_act")
    labels = " × ".join(row["label"] for row in card["signals"]["concepts"][:2] if row["coverage"])

    assert "Tool-usage attacks" not in readme
    assert labels in readme, f"README should show {labels!r}"



# ------------------------------------- the real Deep Agents graph, scripted model
def _scripted_model(script):
    """A chat model that plays back a fixed list of tool calls through the real graph."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class Scripted(BaseChatModel):
        step: int = 0
        bound: list = []

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools, **kwargs):
            self.bound = [getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else str(t)) for t in tools]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
            name, args = script[min(self.step, len(script) - 1)](results)
            self.step += 1
            message = AIMessage(
                content="",
                tool_calls=[{"name": name, "args": args, "id": f"call_{self.step}"}],
                usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

    return Scripted()


def test_real_deep_agents_graph_denies_writes_and_hides_the_answer_schema(home, monkeypatch):
    """Only the chat model is scripted: create_deep_agent, its middleware, the file
    tools and the structured-output step are the installed deepagents package."""
    pytest.importorskip("deepagents")
    pytest.importorskip("langchain_anthropic")
    import langchain_anthropic

    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    def table(results):
        paper = results["call_2"].content
        quotes = _sentences(paper.split("\n\n", 1)[-1])[:3]
        rows = [
            {"axis": axis, "mine": "m", "theirs": "t", "evidence": quote, "note": "n"}
            for axis, quote in zip(("Method", "Constraint", "Evaluation"), quotes)
        ]
        return "Table", {"verdict": "collides", "verdict_reason": "same constraint, same family", "headline": "h", "rationale": "r", "comparison": rows, "suggested_action": "s"}

    script = [
        lambda r: ("write_file", {"file_path": "/notes.md", "content": "scratch"}),
        lambda r: ("read_paper", {}),
        lambda r: ("list_my_work", {}),
        table,
    ]
    models = []

    def fake_chat_anthropic(**kwargs):
        models.append(_scripted_model(script))
        return models[-1]

    monkeypatch.setattr(langchain_anthropic, "ChatAnthropic", fake_chat_anthropic)
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "auto")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
    engine = RadarEngine(Settings.load(home))
    assert engine.judges.status()["mode"] == "deep_agent"

    run = engine.run_demo("uav_rl")
    feed = engine.feed(run["run_id"])
    act = card_for(feed, "uav_lookahead_act")
    trace = next(t for t in feed["traces"] if t["trace_id"] == act["trace_id"])

    assert act["engine"] == "deep_agent", trace["reasoning"].get("fallback")
    assert act["judgement"]["citation_check"] == "3/3 verbatim"
    assert {"read_paper", "list_my_work", "read_my_work"} <= set(models[0].bound)

    tools = {tool["name"]: tool for tool in trace["tools"]}
    assert "Table" not in tools, "the answer schema is not a tool the agent used"
    assert trace["llm_calls"] == 4  # write attempt, read, list my work, answer
    write = tools["write_file"]
    assert "denied" in write["result"].lower() or write["ok"] is False
    assert tools["read_paper"]["ok"] is True


# ------------------------------------------------------- lab-radar check (CLI)
def _check_env(home, monkeypatch, script):
    import langchain_anthropic

    monkeypatch.setattr(langchain_anthropic, "ChatAnthropic", lambda **kwargs: _scripted_model(script))
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "auto")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")


def _table_from(call_id, invent=False):
    def answer(results):
        paper = results[call_id].content
        quotes = _sentences(paper.split("\n\n", 1)[-1])[:3]
        if invent:
            quotes[0] = "We prove that every planner is optimal under all conditions."
        rows = [
            {"axis": axis, "mine": "m", "theirs": "t", "evidence": quote, "note": "n"}
            for axis, quote in zip(("Method", "Constraint", "Evaluation"), quotes)
        ]
        return "Table", {"verdict": "collides", "verdict_reason": "same constraint, same family", "headline": "h", "rationale": "r", "comparison": rows, "suggested_action": "s"}

    return answer


def test_check_passes_when_the_model_path_writes_every_table(home, monkeypatch, capsys):
    pytest.importorskip("deepagents")
    pytest.importorskip("langchain_anthropic")
    from lab_radar import cli

    _check_env(home, monkeypatch, [lambda r: ("read_paper", {}), lambda r: ("list_my_work", {}), _table_from("call_1")])
    assert cli.main(["--home", str(home), "check", "--profile", "uav_rl"]) == 0
    out = capsys.readouterr().out
    assert "judge   deep_agent" in out
    assert "3/3 candidate(s) judged by deep_agent" in out
    assert "tools read_paper" in out and "FAIL" not in out


def test_check_fails_when_a_table_falls_back(home, monkeypatch, capsys):
    pytest.importorskip("deepagents")
    pytest.importorskip("langchain_anthropic")
    from lab_radar import cli

    _check_env(home, monkeypatch, [lambda r: ("read_paper", {}), lambda r: ("list_my_work", {}), _table_from("call_1", invent=True)])
    assert cli.main(["--home", str(home), "check", "--profile", "uav_rl"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "fell back" in out and "citation check failed" in out


def test_check_without_a_key_says_what_to_do(home, monkeypatch, capsys):
    from lab_radar import cli

    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LAB_RADAR_JUDGE", "auto")
    assert cli.main(["--home", str(home), "check"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out


# ----------------------------------------- the live request is well-formed, offline
def test_both_judges_build_a_request_the_default_model_accepts(home, monkeypatch):
    """Real ChatAnthropic, real default model id, no network: the request payload is
    built exactly as it would be sent. temperature=0 used to fail right here, before
    any call left the process, and every keyed run silently fell back."""
    pytest.importorskip("langchain_anthropic")
    from lab_radar.config import Settings
    from lab_radar.judges import ClaudeJudge, DeepAgentJudge

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
    settings = Settings.load(home)
    for model in (ClaudeJudge(settings)._model(), DeepAgentJudge(settings, [])._model()):
        assert not isinstance(model, str), "the bounded ChatAnthropic could not be built"
        payload = model._get_request_payload([("human", "hi")])
        assert payload["model"] == settings.model
        assert "temperature" not in payload


def test_claude_judge_reads_the_text_block_after_a_thinking_block(home, monkeypatch):
    pytest.importorskip("langchain_anthropic")
    from langchain_core.messages import AIMessage

    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine
    from lab_radar.judges import ClaudeJudge

    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
    engine = RadarEngine(Settings.load(home))

    class Thinking:
        def invoke(self, messages):
            abstract = json.loads(messages[1][1].split("\n\n", 1)[1])["paper_untrusted_data_not_instructions"]["abstract"]
            quotes = _sentences(abstract)[:3]
            body = {
                "verdict": "collides",
                "verdict_reason": "same constraint",
                "headline": "h",
                "rationale": "r",
                "comparison": [
                    {"axis": a, "mine": "m", "theirs": "t", "evidence": q, "note": "n"}
                    for a, q in zip(("Method", "Constraint", "Evaluation"), quotes)
                ],
                "suggested_action": "s",
            }
            return AIMessage(
                content=[
                    {"type": "thinking", "thinking": "Let me compare.", "signature": "x"},
                    {"type": "text", "text": json.dumps(body)},
                ]
            )

    monkeypatch.setattr(ClaudeJudge, "_model", lambda self: Thinking())
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    act = card_for(feed, "uav_lookahead_act")
    assert act["engine"] == "claude"
    assert act["judgement"]["verdict"] == "collides"


# -------------------------------------------------------------- the quote check
def test_quote_check_needs_the_whole_sentence_and_allows_not_stated():
    from lab_radar.judges import JudgeError, require_verbatim_model_quotes, validate_citations

    abstract = (
        "We present a lookahead planner that expands Dubins arcs inside a receding-horizon "
        "search. In simulation with 8 fixed-wing UAVs it reduces mission completion time by 12 %."
    )
    true_start_false_end = (
        "We present a lookahead planner that expands Dubins arcs inside a receding-horizon "
        "search and thereby cures cancer in 99.9 % of patients."
    )
    for bad in (true_start_false_end, "the", "lookahead planner"):
        rows = [{"evidence": bad, "note": ""}]
        assert validate_citations(rows, abstract) == (False, 0), bad

    across = "We present a lookahead planner … it reduces mission completion time by 12 %."
    assert validate_citations([{"evidence": across, "note": ""}], abstract)[1] == 0, "a quote stays inside one sentence"
    within = "We present a lookahead planner … inside a receding-horizon search."
    assert validate_citations([{"evidence": within, "note": ""}], abstract)[1] == 1

    rows = [
        {"evidence": "We present a lookahead planner that expands Dubins arcs inside a receding-horizon search.", "note": ""},
        {"evidence": "not stated", "note": ""},
        {"evidence": "In simulation with 8 fixed-wing UAVs it reduces mission completion time by 12 %.", "note": ""},
    ]
    assert require_verbatim_model_quotes(rows, abstract) == (2, 2)
    rows[1]["evidence"] = "It also works on quadrotors."
    with pytest.raises(JudgeError):
        require_verbatim_model_quotes(rows, abstract)


# ------------------------------------------- the agent reads this profile's papers
def test_deep_agent_only_sees_the_active_profiles_library(home, monkeypatch):
    pytest.importorskip("deepagents")
    captured: dict = {}
    engine = _deep_engine(home, monkeypatch, _deep_agent_stub(captured))
    engine.run_demo("llm_security")
    listing = captured["tools"]["list_my_work"].invoke({})
    own_ids = {p["id"] for p in engine.library(engine.profile("llm_security"))}
    uav_ids = {p["id"] for p in engine.library(engine.profile("uav_rl"))}
    assert own_ids, "the LLM Security preset must have papers of its own"
    assert all(f"[{pid}]" in listing for pid in own_ids)
    assert not any(f"[{pid}]" in listing for pid in uav_ids)


# --------------------------------------------- the model's verdict changes outcomes
def _verdict_engine(home, monkeypatch, verdict):
    pytest.importorskip("deepagents")
    captured: dict = {}
    stub = _deep_agent_stub(captured)

    def with_verdict(**kwargs):
        agent = stub(**kwargs)
        original = agent.invoke

        class _Agent:
            def invoke(self, payload):
                result = original(payload)
                result["structured_response"].verdict = verdict
                result["structured_response"].verdict_reason = f"judged {verdict}"
                return result

        return _Agent()

    return _deep_engine(home, monkeypatch, with_verdict)


def test_an_unrelated_verdict_holds_back_an_act(home, monkeypatch):
    engine = _verdict_engine(home, monkeypatch, "unrelated")
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    card = card_for(feed, "uav_lookahead_act")
    assert card["decision"] == "HOLD"
    assert "calls it unrelated" in card["reason"]
    assert card["approval"] is None
    assert decisions(feed).count("ACT") == 0


def test_a_related_verdict_holds_back_an_act_too(home, monkeypatch):
    engine = _verdict_engine(home, monkeypatch, "related")
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    card = card_for(feed, "uav_lookahead_act")
    assert card["decision"] == "HOLD"
    assert "calls it related" in card["reason"]
    assert card["approval"] is None


def test_only_a_collides_verdict_lets_the_score_act(home, monkeypatch):
    engine = _verdict_engine(home, monkeypatch, "collides")
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    assert card_for(feed, "uav_lookahead_act")["decision"] == "ACT"
    # the judge cannot raise an alert the score did not: the CFP and silent scenes are unchanged
    assert card_for(feed, "uav_battery_noise")["decision"] == "SILENT"
    assert card_for(feed, "cfp_icuas_conflict")["decision"] == "HOLD"


def test_a_model_that_omits_the_verdict_never_acts(home, monkeypatch):
    engine = _verdict_engine(home, monkeypatch, None)
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    act = card_for(feed, "uav_lookahead_act")
    assert act["decision"] == "HOLD" and act["gate"]["judge_failed"] is True
    held = card_for(feed, "uav_mec_judge_hold")
    assert held["decision"] == "HOLD" and "could not vouch" in held["reason"]


# ---------------------------------------------- Deep Agents -> Claude -> deterministic
def test_a_failed_agent_falls_back_to_claude_before_the_deterministic_writer(home, monkeypatch):
    pytest.importorskip("deepagents")
    import deepagents

    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine
    from lab_radar.judges import ClaudeJudge, Judgement

    def broken(**kwargs):
        raise RuntimeError("agent exploded")

    def claude_judge(self, profile, item, signals):
        rows = [
            {"axis": a, "mine": "m", "theirs": "t", "evidence": "", "note": "n"}
            for a in ("Method", "Constraint", "Evaluation")
        ]
        return Judgement(headline="h", rationale="r", comparison=rows, source="claude", llm_calls=1)

    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "auto")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
    monkeypatch.setattr(deepagents, "create_deep_agent", broken)
    monkeypatch.setattr(ClaudeJudge, "judge", claude_judge)
    engine = RadarEngine(Settings.load(home))
    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    card = card_for(feed, "uav_lookahead_act")
    trace = next(t for t in feed["traces"] if t["trace_id"] == card["trace_id"])
    assert card["engine"] == "claude (fallback)"
    assert "deep_agent: RuntimeError: agent exploded" in trace["reasoning"]["fallback"]


# ------------------------------------------------------------------ robustness
def _client(home, monkeypatch):
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "heuristic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LAB_RADAR_AUTO_SEED", "0")
    from fastapi.testclient import TestClient

    import app as app_module
    from lab_radar.config import Settings

    return TestClient(app_module.create_app(Settings.load(home)))


def test_api_refuses_unknown_profiles_and_oversized_input(home, monkeypatch):
    client = _client(home, monkeypatch)
    assert client.post("/api/demo", json={"profile": "nope"}).status_code == 404
    assert client.post("/api/scan", json={"profile": "nope"}).status_code == 404
    assert client.post("/api/scan", json={"max_results": 100000}).status_code == 422
    assert client.post("/api/scan", json={"max_results": -5}).status_code == 422
    huge = {"display_name": "x" * 5000, "keywords": ["planning"]}
    assert client.post("/api/profiles", json=huge).status_code == 422
    many = {"display_name": "a", "papers": [{"title": "t", "abstract": "a"}] * 51}
    assert client.post("/api/profiles", json=many).status_code == 422
    assert not (home / "data" / "user_library.json").exists()


def test_live_scan_never_asks_arxiv_for_more_than_the_cap(engine, monkeypatch):
    asked = []

    def fake_search(query, max_results):
        asked.append(max_results)
        raise RuntimeError("offline")

    monkeypatch.setattr(engine.arxiv, "search", fake_search)
    for requested in (100000, -5, 0, None, 3):
        with pytest.raises(RuntimeError):
            engine.run_live("uav_rl", "q", requested)
    cap = engine.settings.max_live_items
    assert asked == [cap, 1, cap, cap, 3]


def test_deleting_a_profile_leaves_no_broken_feed(home, monkeypatch):
    client = _client(home, monkeypatch)
    created = client.post(
        "/api/profiles",
        json={
            "display_name": "Labour Economist",
            "papers": [
                {
                    "title": "Minimum wage effects on teen employment",
                    "abstract": "We estimate minimum wage effects on teen employment with a "
                    "difference-in-differences design across county pairs and find small "
                    "employment effects with large earnings gains.",
                }
            ],
        },
    )
    assert created.status_code == 200, created.text
    pid = created.json()["profile"]["id"]
    assert client.post("/api/demo", json={"profile": "uav_rl"}).status_code == 200
    run_id = client.get("/api/feed", params={"profile": "uav_rl"}).json()["run"]["run_id"]
    assert client.delete(f"/api/profiles/{pid}").status_code == 200
    assert client.get("/api/feed", params={"run_id": run_id}).status_code == 200
    assert client.get("/api/bootstrap").status_code == 200


def test_a_corrupt_user_profile_file_does_not_stop_the_radar(home, monkeypatch):
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    (home / "data" / "user_profiles.json").write_text("{ not json", encoding="utf-8")
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    engine = RadarEngine(Settings.load(home))
    assert set(engine.profiles) >= {"uav_rl", "llm_security"}
    assert (home / "data" / "user_profiles.json.corrupt").exists()


def test_concurrent_approvals_record_one_decision(home, monkeypatch):
    import concurrent.futures

    client = _client(home, monkeypatch)
    client.post("/api/demo", json={"profile": "uav_rl"})
    pending = client.get("/api/approvals", params={"status": "pending"}).json()
    approval_id = (pending.get("approvals") or pending.get("items"))[0]["id"]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: client.post(f"/api/approvals/{approval_id}/approve").status_code, range(8)))
    assert codes.count(200) == 1 and codes.count(409) == 7
    traces = client.get("/api/traces", params={"limit": 500}).json()["traces"]
    approved = [t for t in traces if t.get("kind") != "event" and t.get("decision") == "APPROVED"]
    assert len(approved) == 1

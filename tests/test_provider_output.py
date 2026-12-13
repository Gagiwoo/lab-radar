"""The answer path a keyed run actually takes.

For a model whose profile supports structured output (Claude does), langchain's agent
uses the *provider* strategy: the answer comes back as JSON text in the final
message, with no `Table` tool call. The other scripted tests answer through a tool
call; this one drives the real deepagents graph the way the keyed run will.
"""

from __future__ import annotations

import json

import pytest

from tests.test_scenarios import _sentences


def _provider_model(script, bound):
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class ProviderScripted(BaseChatModel):
        step: int = 0

        @property
        def _llm_type(self) -> str:
            return "scripted-provider"

        def bind_tools(self, tools, **kwargs):
            bound.append(kwargs)
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
            kind, payload = script[min(self.step, len(script) - 1)](results)
            self.step += 1
            usage = {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
            if kind == "answer":
                message = AIMessage(content=json.dumps(payload), usage_metadata=usage)
            else:
                message = AIMessage(
                    content="",
                    tool_calls=[{"name": kind, "args": payload, "id": f"call_{self.step}"}],
                    usage_metadata=usage,
                )
            return ChatResult(generations=[ChatGeneration(message=message)])

    return ProviderScripted(profile={"structured_output": True})


def test_the_provider_structured_output_path_is_what_a_keyed_run_uses(home, monkeypatch):
    pytest.importorskip("deepagents")
    langchain_anthropic = pytest.importorskip("langchain_anthropic")
    from lab_radar.config import Settings
    from lab_radar.engine import RadarEngine

    def answer(results):
        abstract = results["call_1"].content.split("\n\n", 1)[-1]
        rows = [
            {"axis": axis, "mine": "m", "theirs": "t", "evidence": quote, "note": "n"}
            for axis, quote in zip(("Method", "Constraint", "Evaluation"), _sentences(abstract)[:3])
        ]
        return "answer", {
            "verdict": "collides",
            "verdict_reason": "same turn-rate constraint on a multi-UAV planner",
            "headline": "h",
            "rationale": "r",
            "comparison": rows,
            "suggested_action": "s",
        }

    script = [
        lambda r: ("read_paper", {}),
        lambda r: ("list_my_work", {}),
        lambda r: ("read_my_work", {"paper_id": "kmpl_2026"}),
        lambda r: ("search_my_work", {"query": "turn-rate limit fixed-wing"}),
        answer,
    ]
    bound: list = []
    monkeypatch.setattr(langchain_anthropic, "ChatAnthropic", lambda **kw: _provider_model(script, bound))
    monkeypatch.setenv("LAB_RADAR_HOME", str(home))
    monkeypatch.setenv("LAB_RADAR_JUDGE", "auto")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
    engine = RadarEngine(Settings.load(home))

    feed = engine.feed(engine.run_demo("uav_rl")["run_id"])
    act = next(c for c in feed["items"] if c["scenario_id"] == "uav_lookahead_act")
    trace = next(t for t in feed["traces"] if t["trace_id"] == act["trace_id"])

    assert act["engine"] == "deep_agent", trace["reasoning"]["fallback"]
    assert act["decision"] == "ACT"
    assert act["judgement"]["citation_check"] == "3/3 verbatim"
    # the schema went to the model as a provider response format, not as a tool
    assert any("response_format" in kwargs or "ls_structured_output_format" in kwargs for kwargs in bound)
    names = [tool["name"] for tool in trace["tools"]]
    assert {"read_paper", "list_my_work", "read_my_work", "search_my_work"} <= set(names)
    search = next(t for t in trace["tools"] if t["name"] == "search_my_work")
    assert "kmpl_2026" in str(search.get("result", "")), search
    assert "Table" not in names
    assert trace["llm_calls"] == 5 and trace["tokens"]["total"] == 750

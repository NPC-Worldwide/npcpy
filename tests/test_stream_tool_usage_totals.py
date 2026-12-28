"""Streaming usage must be summed across every tool-loop turn, not overwritten."""
from types import SimpleNamespace as NS

import pytest

import npcpy.llm_funcs as llm_funcs
import npcpy.streaming as streaming
from npcpy.streaming import StreamConfig, create_tool_agent_stream

TOOLS = [{"type": "function", "function": {"name": "noop", "description": "n",
                                           "parameters": {"type": "object", "properties": {}}}}]
EXECUTORS = {"noop": {"type": "python", "func": lambda **kw: "ok"}}


def _openai_turns():
    tool_chunk = NS(choices=[NS(delta=NS(content=None, tool_calls=[
        NS(index=0, id="t1", type="function", function=NS(name="noop", arguments="{}"))]))],
        usage=None)
    usage1 = NS(choices=[], usage=NS(prompt_tokens=100, completion_tokens=10))
    text = NS(choices=[NS(delta=NS(content="done", tool_calls=None))], usage=None)
    usage2 = NS(choices=[], usage=NS(prompt_tokens=150, completion_tokens=20))
    return "openai", [[tool_chunk, usage1], [text, usage2]]


def _ollama_turns():
    tool_chunk = NS(message={"content": "", "tool_calls": [
        {"id": "t1", "function": {"name": "noop", "arguments": {}}}]},
        prompt_eval_count=100, eval_count=10)
    text = NS(message={"content": "done"}, prompt_eval_count=150, eval_count=20)
    return "ollama", [[tool_chunk], [text]]


def _ollama_dict_turns():
    tool_chunk = {
        "message": {"content": "", "tool_calls": [
            {"id": "t1", "function": {"name": "noop", "arguments": {}}}
        ]},
        "done": True,
        "prompt_eval_count": 100,
        "eval_count": 10,
    }
    text = {
        "message": {"content": "done"},
        "done": True,
        "prompt_eval_count": 150,
        "eval_count": 20,
    }
    return "ollama", [[tool_chunk], [text]]


def _usage_dict_turns():
    tool_chunk = NS(choices=[NS(delta=NS(content=None, tool_calls=[
        NS(index=0, id="t1", type="function", function=NS(name="noop", arguments="{}"))]))],
        usage=None)
    usage1 = {"type": "usage", "input_tokens": 100, "output_tokens": 10}
    text = NS(choices=[NS(delta=NS(content="done", tool_calls=None))], usage=None)
    usage2 = {"type": "usage", "input_tokens": 150, "output_tokens": 20}
    return "openai", [[tool_chunk, usage1], [text, usage2]]


@pytest.mark.parametrize(
    "make_turns", [_openai_turns, _ollama_turns, _ollama_dict_turns, _usage_dict_turns]
)
def test_create_tool_agent_stream_sums_usage_over_turns(monkeypatch, make_turns):
    provider, turns = make_turns()
    calls = iter(turns)
    monkeypatch.setattr(streaming, "get_llm_response",
                        lambda *a, **k: {"response": iter(next(calls)), "usage": {}})
    cfg = StreamConfig(model="m", provider=provider, messages=[], commandstr="hi")
    events = list(create_tool_agent_stream(cfg, TOOLS, EXECUTORS))
    usage = [e for e in events if e.type == "usage"][-1].data
    assert (usage["input_tokens"], usage["output_tokens"]) == (250, 30)


@pytest.mark.parametrize("make_turns", [_openai_turns, _ollama_turns, _ollama_dict_turns])
def test_agent_run_stream_sums_usage_over_turns(monkeypatch, make_turns):
    from npcpy.npc_compiler import Agent
    provider, turns = make_turns()
    calls = iter(turns)
    tail = [NS(choices=[NS(delta=NS(content="end", tool_calls=None))], usage=None)]
    monkeypatch.setattr(llm_funcs, "get_llm_response",
                        lambda *a, **k: {"response": iter(next(calls, tail)), "usage": {}})
    monkeypatch.setattr(streaming, "resolve_npc_tools", lambda *a, **k: (TOOLS, EXECUTORS))
    agent = Agent(name="a", primary_directive="d", model="m", provider=provider)
    events = list(agent.run_stream("hi"))
    usage = [e for e in events if isinstance(e, dict) and e.get("type") == "usage"][-1]
    assert (usage["input_tokens"], usage["output_tokens"]) == (250, 30)


def test_create_tool_agent_stream_counts_usage_of_non_stream_response(monkeypatch):
    monkeypatch.setattr(streaming, "get_llm_response",
                        lambda *a, **k: {"response": "hello",
                                         "usage": {"input_tokens": 7, "output_tokens": 3}})
    cfg = StreamConfig(model="m", provider="openai", messages=[], commandstr="hi")
    events = list(create_tool_agent_stream(cfg, TOOLS, EXECUTORS))
    usage = [e for e in events if e.type == "usage"][-1].data
    assert (usage["input_tokens"], usage["output_tokens"]) == (7, 3)


def test_agent_run_stream_requests_include_usage_and_sums_usage_dicts(monkeypatch):
    from npcpy.npc_compiler import Agent
    tool_chunk = NS(choices=[NS(delta=NS(content=None, tool_calls=[
        NS(index=0, id="t1", type="function", function=NS(name="noop", arguments="{}"))]))],
        usage=None)
    usage1 = {"type": "usage", "input_tokens": 100, "output_tokens": 10, "cost": 0.0015}
    text = NS(choices=[NS(delta=NS(content="done", tool_calls=None))], usage=None)
    usage2 = {"type": "usage", "input_tokens": 150, "output_tokens": 20, "cost": 0.0025}
    turns = iter([[tool_chunk, usage1], [text, usage2]])
    tail = [NS(choices=[NS(delta=NS(content="end", tool_calls=None))], usage=None)]
    seen_include_usage = []

    def fake_get_llm_response(*a, **k):
        seen_include_usage.append(k.get("include_usage"))
        return {"response": iter(next(turns, tail)), "usage": {}}

    monkeypatch.setattr(llm_funcs, "get_llm_response", fake_get_llm_response)
    monkeypatch.setattr(streaming, "resolve_npc_tools", lambda *a, **k: (TOOLS, EXECUTORS))
    agent = Agent(name="a", primary_directive="d", model="m", provider="openai")
    events = list(agent.run_stream("hi"))
    assert seen_include_usage and all(flag is True for flag in seen_include_usage)
    usage_events = [e for e in events if isinstance(e, dict) and e.get("type") == "usage"]
    assert usage_events
    usage = usage_events[-1]
    assert (usage["input_tokens"], usage["output_tokens"]) == (250, 30)
    assert usage["cost"] == pytest.approx(0.0040)

def test_create_tool_agent_stream_preserves_provider_usage_cost(monkeypatch):
    text = NS(choices=[NS(delta=NS(content="done", tool_calls=None))], usage=None)
    usage_chunk = {"type": "usage", "input_tokens": 120, "output_tokens": 45, "cost": 0.0042}
    monkeypatch.setattr(streaming, "get_llm_response",
                        lambda *a, **k: {"response": iter([text, usage_chunk]), "usage": {}})
    cfg = StreamConfig(model="m", provider="openai", messages=[], commandstr="hi")
    events = list(create_tool_agent_stream(cfg, TOOLS, EXECUTORS))
    usage = [e for e in events if e.type == "usage"][-1].data
    assert usage["input_tokens"] == 120
    assert usage["output_tokens"] == 45
    assert usage["cost"] == pytest.approx(0.0042)

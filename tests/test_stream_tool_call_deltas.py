from types import SimpleNamespace

from npcpy.streaming import accumulate_tool_call_deltas


def delta(index=None, id=None, name=None, arguments=None):
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, id=id, function=function)


def test_indexed_deltas_are_merged_by_index():
    collected = []
    accumulate_tool_call_deltas(collected, [delta(0, "call_a", "search", '{"q":')])
    accumulate_tool_call_deltas(collected, [delta(0, None, None, '"x"}')])
    accumulate_tool_call_deltas(collected, [delta(1, "call_b", "open", "{}")])

    assert [tc["id"] for tc in collected] == ["call_a", "call_b"]
    assert collected[0]["function"] == {"name": "search", "arguments": '{"q":"x"}'}
    assert collected[1]["function"] == {"name": "open", "arguments": "{}"}


def test_parallel_calls_without_index_stay_separate():
    # Some OpenAI-compatible endpoints send index=None on every tool call delta.
    collected = []
    accumulate_tool_call_deltas(collected, [
        delta(None, "call_a", "search", '{"q": "a"}'),
        delta(None, "call_b", "open", '{"url": "b"}'),
    ])

    assert [tc["id"] for tc in collected] == ["call_a", "call_b"]
    assert collected[0]["function"] == {"name": "search", "arguments": '{"q": "a"}'}
    assert collected[1]["function"] == {"name": "open", "arguments": '{"url": "b"}'}


def test_interleaved_calls_without_index_resume_by_id():
    collected = []
    accumulate_tool_call_deltas(collected, [
        delta(None, "call_a", "search", '{"q":'),
        delta(None, "call_b", "open", "{}"),
        delta(None, "call_a", None, '"x"}'),
    ])

    assert [tc["id"] for tc in collected] == ["call_a", "call_b"]
    assert collected[0]["function"] == {"name": "search", "arguments": '{"q":"x"}'}
    assert collected[1]["function"] == {"name": "open", "arguments": "{}"}


def test_chunked_call_without_index_continues_the_last_call():
    collected = []
    accumulate_tool_call_deltas(collected, [delta(None, "call_a", "search", '{"q":')])
    accumulate_tool_call_deltas(collected, [delta(None, None, None, ' "x"}')])
    accumulate_tool_call_deltas(collected, [delta(None, "call_b", "open", "{}")])

    assert [tc["id"] for tc in collected] == ["call_a", "call_b"]
    assert collected[0]["function"]["arguments"] == '{"q": "x"}'
    assert collected[1]["function"]["arguments"] == "{}"


def test_agent_run_stream_executes_fragmented_llamacpp_tool_call(monkeypatch):
    import npcpy.llm_funcs as llm_funcs
    import npcpy.streaming as streaming
    from npcpy.npc_compiler import Agent

    calls = []

    def weather(city):
        calls.append(city)
        return "sunny"

    tools = [{"type": "function", "function": {
        "name": "weather",
        "description": "Look up the weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }}]
    executors = {"weather": {"type": "python", "func": weather}}
    chunks = [
        {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "call_weather", "type": "function",
            "function": {"name": "weather", "arguments": '{"city":'},
        }]}}]},
        {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "function": {"arguments": '"Paris"}'},
        }]}}]},
    ]
    monkeypatch.setattr(llm_funcs, "get_llm_response",
                        lambda *args, **kwargs: {"response": iter(chunks)})
    monkeypatch.setattr(streaming, "resolve_npc_tools",
                        lambda *args, **kwargs: (tools, executors))

    agent = Agent(name="a", primary_directive="d", model="m", provider="llamacpp")
    events = list(agent.run_stream("What's the weather in Paris?", max_iterations=1))

    assert calls == ["Paris"]
    assert {
        "type": "tool_result",
        "name": "weather",
        "id": "call_weather",
        "args": {"city": "Paris"},
        "result": "sunny",
        "stop_requested": False,
    } in events

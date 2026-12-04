"""Streamed tool-call turns must keep the model's reasoning in the history.

DeepSeek thinking mode rejects the follow-up request when the assistant
message carrying ``tool_calls`` lacks its ``reasoning_content``.
"""

from types import SimpleNamespace as NS

from npcpy import llm_funcs, streaming
from npcpy.streaming import StreamConfig, create_tool_agent_stream

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "noop",
            "description": "n",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
EXECUTORS = {"noop": {"type": "python", "func": lambda **kw: "ok"}}


def _delta(content=None, reasoning_content=None, tool_calls=None):
    return NS(
        choices=[
            NS(
                delta=NS(
                    content=content,
                    reasoning_content=reasoning_content,
                    tool_calls=tool_calls,
                )
            )
        ],
        usage=None,
    )


def _turns():
    tool_turn = [
        _delta(reasoning_content="I should "),
        _delta(reasoning_content="call noop."),
        _delta(
            tool_calls=[
                NS(
                    index=0,
                    id="t1",
                    type="function",
                    function=NS(name="noop", arguments="{}"),
                )
            ]
        ),
    ]
    final_turn = [_delta(reasoning_content="Done thinking.", content="done")]
    return [tool_turn, final_turn]


def _recording_llm(sent):
    calls = iter(_turns())
    tail = [_delta(content="end")]

    def fake(*args, **kwargs):
        sent.append([dict(m) for m in kwargs.get("messages") or []])
        return {"response": iter(next(calls, tail)), "usage": {}}

    return fake


def _assistant_tool_turn(sent):
    msgs = [m for m in sent[1] if m.get("role") == "assistant" and m.get("tool_calls")]
    assert len(msgs) == 1
    return msgs[0]


def test_create_tool_agent_stream_replays_reasoning(monkeypatch):
    sent = []
    monkeypatch.setattr(streaming, "get_llm_response", _recording_llm(sent))
    cfg = StreamConfig(
        model="deepseek-reasoner", provider="deepseek", messages=[], commandstr="hi"
    )
    list(create_tool_agent_stream(cfg, TOOLS, EXECUTORS))
    assert _assistant_tool_turn(sent)["reasoning_content"] == "I should call noop."


def test_agent_run_stream_replays_reasoning(monkeypatch):
    from npcpy.npc_compiler import Agent

    sent = []
    monkeypatch.setattr(llm_funcs, "get_llm_response", _recording_llm(sent))
    monkeypatch.setattr(
        streaming, "resolve_npc_tools", lambda *a, **k: (TOOLS, EXECUTORS)
    )
    agent = Agent(
        name="a", primary_directive="d", model="deepseek-reasoner", provider="deepseek"
    )
    list(agent.run_stream("hi"))
    assert _assistant_tool_turn(sent)["reasoning_content"] == "I should call noop."


def test_tool_turn_without_reasoning_has_no_reasoning_key(monkeypatch):
    sent = []
    turns = iter(
        [
            [
                _delta(
                    tool_calls=[
                        NS(
                            index=0,
                            id="t1",
                            type="function",
                            function=NS(name="noop", arguments="{}"),
                        )
                    ]
                )
            ],
            [_delta(content="done")],
        ]
    )

    def fake(*args, **kwargs):
        sent.append([dict(m) for m in kwargs.get("messages") or []])
        return {"response": iter(next(turns)), "usage": {}}

    monkeypatch.setattr(streaming, "get_llm_response", fake)
    cfg = StreamConfig(model="m", provider="openai", messages=[], commandstr="hi")
    list(create_tool_agent_stream(cfg, TOOLS, EXECUTORS))
    assert "reasoning_content" not in _assistant_tool_turn(sent)

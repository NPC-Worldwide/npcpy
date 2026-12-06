"""Agent.run (non-stream) must keep the model's reasoning on the tool-call turn.

DeepSeek thinking mode rejects the follow-up request when the assistant
message carrying ``tool_calls`` lacks its ``reasoning_content``.
"""

from npcpy import llm_funcs
from npcpy.npc_compiler import Agent

TC = {"id": "t1", "type": "function", "function": {"name": "noop", "arguments": "{}"}}


def _run(monkeypatch, stored_turn):
    sent = []
    calls = [0]

    def fake(prompt, messages=None, **kwargs):
        sent.append([dict(m) for m in messages or []])
        calls[0] += 1
        if calls[0] == 1:
            return {
                "response": None,
                "output": None,
                "tool_calls": [TC],
                "messages": list(messages or []) + [stored_turn],
            }
        return {"response": "done", "output": "done", "messages": messages}

    monkeypatch.setattr(llm_funcs, "get_llm_response", fake)
    agent = Agent(
        name="a", primary_directive="d", model="deepseek-reasoner", provider="deepseek"
    )
    agent.tool_map = {"noop": lambda **kw: "ok"}
    assert agent.run("hi", require_permission=False) == "done"
    return [m for m in sent[1] if m.get("role") == "assistant"]


def test_reasoning_content_is_replayed(monkeypatch):
    turn = {"role": "assistant", "content": None, "tool_calls": [TC],
            "reasoning_content": "I should call noop."}
    assistants = _run(monkeypatch, turn)
    assert len(assistants) == 1
    assert assistants[0]["reasoning_content"] == "I should call noop."


def test_thinking_blocks_are_replayed(monkeypatch):
    blocks = [{"type": "thinking", "thinking": "hmm", "signature": "sig"}]
    turn = {"role": "assistant", "content": None, "tool_calls": [TC],
            "thinking_blocks": blocks}
    assistants = _run(monkeypatch, turn)
    assert len(assistants) == 1
    assert assistants[0]["thinking_blocks"] == blocks


def test_no_reasoning_keys_when_absent(monkeypatch):
    turn = {"role": "assistant", "content": None, "tool_calls": [TC]}
    assistants = _run(monkeypatch, turn)
    assert len(assistants) == 1
    assert "reasoning_content" not in assistants[0]
    assert "thinking_blocks" not in assistants[0]

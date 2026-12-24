"""Agent.run (non-stream) must send tool call arguments back as a JSON string.

The Chat Completions format defines ``function.arguments`` as a string, and
servers that validate the request reject an object.
"""

import json

import pytest

from npcpy import llm_funcs
from npcpy.npc_compiler import Agent


@pytest.mark.parametrize(
    "arguments, expected",
    [
        ('{"city": "Lisbon"}', {"city": "Lisbon"}),
        ({"city": "Lisbon"}, {"city": "Lisbon"}),
        ("{}", {}),
        ("not json", {"raw_arguments": "not json"}),
    ],
)
def test_arguments_are_replayed_as_a_json_string(monkeypatch, arguments, expected):
    call = {"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": arguments}}
    sent = []
    received = []

    def fake(prompt, messages=None, **kwargs):
        sent.append(list(messages or []))
        if len(sent) == 1:
            return {"response": None, "tool_calls": [call], "messages": list(messages or [])}
        return {"response": "done", "messages": messages}

    monkeypatch.setattr(llm_funcs, "get_llm_response", fake)
    agent = Agent(name="a", primary_directive="d", model="m", provider="openai")
    agent.tool_map = {"lookup": lambda **kwargs: received.append(kwargs) or "ok"}

    assert agent.run("hi", require_permission=False) == "done"
    [turn] = [m for m in sent[1] if m.get("tool_calls")]
    replayed = turn["tool_calls"][0]["function"]["arguments"]
    assert isinstance(replayed, str)
    assert json.loads(replayed) == expected
    assert received == [expected]

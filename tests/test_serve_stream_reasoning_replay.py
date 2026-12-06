"""/api/stream tool_agent turns must keep the model's reasoning in the history.

DeepSeek thinking mode rejects the follow-up request when the assistant
message carrying ``tool_calls`` lacks its ``reasoning_content``.
"""

import copy
from types import SimpleNamespace as NS

import pytest

from npcpy import serve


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


TOOL_TURN = [
    _delta(reasoning_content="I should "),
    _delta(reasoning_content="call chat."),
    _delta(
        tool_calls=[
            NS(
                index=0,
                id="t1",
                type="function",
                function=NS(name="chat", arguments="{}"),
            )
        ]
    ),
]
FINAL_TURN = [_delta(reasoning_content="Done thinking.", content="done")]


class _FakeMCPClient:
    available_tools_llm = [
        {
            "type": "function",
            "function": {
                "name": "chat",
                "description": "n",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    tool_map = {"chat": lambda **kw: "ok"}

    def connect_sync(self, path):
        return True

    def is_connected(self):
        return True


@pytest.fixture
def client():
    serve.app.config["TESTING"] = True
    with serve.app.test_client() as c:
        yield c


def test_tool_agent_stream_replays_reasoning_content(client, monkeypatch):
    sent = []
    turns = iter([TOOL_TURN, FINAL_TURN])

    def fake_llm(**kwargs):
        sent.append(copy.deepcopy(kwargs["messages"]))
        return {"response": iter(next(turns, FINAL_TURN)), "usage": {}}

    monkeypatch.setattr(serve, "get_llm_response_with_handling", fake_llm)
    monkeypatch.setattr(serve, "resolve_mcp_server_path", lambda *a, **k: "/fake/mcp.py")
    monkeypatch.setattr(serve, "MCPClientNPC", _FakeMCPClient)
    if hasattr(serve.app, "mcp_clients_cache"):
        monkeypatch.setattr(serve.app, "mcp_clients_cache", {})

    resp = client.post(
        "/api/stream",
        json={
            "commandstr": "hi",
            "conversationId": "conv-reasoning-replay",
            "model": "deepseek-reasoner",
            "provider": "deepseek",
            "executionMode": "tool_agent",
            "mcpServerPath": "/fake/mcp.py",
            "maxAgentIterations": 2,
            "extractMemories": False,
        },
    )
    resp.get_data()

    assert len(sent) >= 2
    tool_turns = [m for m in sent[1] if m.get("role") == "assistant" and m.get("tool_calls")]
    assert tool_turns, sent[1]
    assert tool_turns[-1].get("reasoning_content") == "I should call chat."

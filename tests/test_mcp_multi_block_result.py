"""An MCP tool result can carry several content blocks; none may be dropped."""

import copy
from types import SimpleNamespace as NS

import pytest

from npcpy import serve
from npcpy.streaming import execute_tool


def _text(value):
    return NS(type="text", text=value)


IMAGE = NS(type="image", data="aGk=", mimeType="image/png")


@pytest.mark.parametrize(
    "blocks, expected",
    [
        ([_text("a"), _text("b")], "a\nb"),
        ([IMAGE, _text("caption")], "[image content]\ncaption"),
    ],
)
def test_execute_tool_keeps_every_mcp_content_block(blocks, expected):
    executors = {"t": {"type": "mcp", "tool_func": lambda **kw: NS(content=blocks)}}

    event = execute_tool("t", {}, "id1", executors)

    assert event.type == "tool_result", event.data
    assert event.data["result"] == expected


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
    tool_map = {"chat": lambda **kw: NS(content=[_text("a"), _text("b")])}

    def connect_sync(self, path):
        return True

    def is_connected(self):
        return True


def _delta(content=None, tool_calls=None):
    return NS(
        choices=[NS(delta=NS(content=content, reasoning_content=None, tool_calls=tool_calls))],
        usage=None,
    )


def test_tool_agent_stream_sends_every_mcp_content_block(monkeypatch):
    call = NS(index=0, id="t1", type="function", function=NS(name="chat", arguments="{}"))
    turns = iter([[_delta(tool_calls=[call])]])
    sent = []

    def fake_llm(**kwargs):
        sent.append(copy.deepcopy(kwargs["messages"]))
        return {"response": iter(next(turns, [_delta(content="done")])), "usage": {}}

    monkeypatch.setattr(serve, "get_llm_response_with_handling", fake_llm)
    monkeypatch.setattr(serve, "resolve_mcp_server_path", lambda *a, **k: "/fake/mcp.py")
    monkeypatch.setattr(serve, "MCPClientNPC", _FakeMCPClient)
    if hasattr(serve.app, "mcp_clients_cache"):
        monkeypatch.setattr(serve.app, "mcp_clients_cache", {})
    monkeypatch.setitem(serve.app.config, "TESTING", True)

    with serve.app.test_client() as client:
        client.post(
            "/api/stream",
            json={
                "commandstr": "hi",
                "conversationId": "conv-mcp-multi-block",
                "model": "m",
                "provider": "openai",
                "executionMode": "tool_agent",
                "mcpServerPath": "/fake/mcp.py",
                "maxAgentIterations": 2,
                "extractMemories": False,
            },
        ).get_data()

    assert len(sent) >= 2
    results = [m["content"] for m in sent[1] if m.get("role") == "tool"]
    assert results == ["a\nb"]

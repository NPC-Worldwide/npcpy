"""/api/stream MCP SSE must forward reasoning_content and preserve Ollama thinking."""

import copy
import json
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


def _ollama_chunk(content="", thinking=None, tool_calls=None):
    return {
        "model": "deepseek-r1",
        "message": {
            "role": "assistant",
            "content": content,
            "thinking": thinking,
            "tool_calls": tool_calls,
        },
        "done_reason": None,
    }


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


def _parse_sse(raw_bytes):
    events = []
    for line in raw_bytes.decode("utf-8").splitlines():
        if line.startswith("data: "):
            payload = line[len("data: "):]
            if payload.strip() == "[DONE]":
                continue
            events.append(json.loads(payload))
    return events


@pytest.fixture
def client():
    serve.app.config["TESTING"] = True
    with serve.app.test_client() as c:
        yield c


def test_stream_mcp_sse_emits_litellm_reasoning_content(client, monkeypatch):
    chunks = [
        _delta(reasoning_content="Step 1. "),
        _delta(reasoning_content="Step 2."),
        _delta(reasoning_content=" Final.", content="answer"),
    ]

    def fake_llm(**kwargs):
        return {"response": iter(chunks), "usage": {}}

    monkeypatch.setattr(serve, "get_llm_response_with_handling", fake_llm)
    monkeypatch.setattr(serve, "resolve_mcp_server_path", lambda *a, **k: "/fake/mcp.py")
    monkeypatch.setattr(serve, "MCPClientNPC", _FakeMCPClient)
    if hasattr(serve.app, "mcp_clients_cache"):
        monkeypatch.setattr(serve.app, "mcp_clients_cache", {})

    resp = client.post(
        "/api/stream",
        json={
            "commandstr": "hi",
            "conversationId": "conv-mcp-reasoning-sse",
            "model": "deepseek-reasoner",
            "provider": "deepseek",
            "executionMode": "tool_agent",
            "mcpServerPath": "/fake/mcp.py",
            "maxAgentIterations": 1,
            "extractMemories": False,
        },
    )
    events = _parse_sse(resp.get_data())

    reasoning_parts = [
        choice["delta"]["reasoning_content"]
        for ev in events
        for choice in ev.get("choices", [])
        if choice.get("delta", {}).get("reasoning_content")
    ]
    content_parts = [
        choice["delta"]["content"]
        for ev in events
        for choice in ev.get("choices", [])
        if choice.get("delta", {}).get("content")
    ]
    assert "".join(reasoning_parts) == "Step 1. Step 2. Final."
    assert "".join(content_parts) == "answer"


def test_stream_mcp_sse_ollama_accumulates_thinking_for_tool_replay(client, monkeypatch):
    sent = []
    tool_turn = [
        _ollama_chunk(thinking="Need tool. "),
        _ollama_chunk(
            thinking="Calling chat.",
            tool_calls=[
                {"id": "t1", "function": {"name": "chat", "arguments": {}}}
            ],
        ),
    ]
    final_turn = [_ollama_chunk(content="done", thinking="All set.")]
    turns = iter([tool_turn, final_turn])

    def fake_llm(**kwargs):
        sent.append(copy.deepcopy(kwargs["messages"]))
        return {"response": iter(next(turns, final_turn)), "usage": {}}

    monkeypatch.setattr(serve, "get_llm_response_with_handling", fake_llm)
    monkeypatch.setattr(serve, "resolve_mcp_server_path", lambda *a, **k: "/fake/mcp.py")
    monkeypatch.setattr(serve, "MCPClientNPC", _FakeMCPClient)
    if hasattr(serve.app, "mcp_clients_cache"):
        monkeypatch.setattr(serve.app, "mcp_clients_cache", {})

    resp = client.post(
        "/api/stream",
        json={
            "commandstr": "hi",
            "conversationId": "conv-mcp-ollama-thinking",
            "model": "deepseek-r1",
            "provider": "ollama",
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
    assert tool_turns[-1].get("reasoning_content") == "Need tool. Calling chat."

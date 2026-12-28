"""A streamed tool call whose arguments are not valid JSON (for example, cut at the
output limit) must not run with empty arguments. The model gets an error instead."""

import copy
from types import SimpleNamespace as NS

import pytest

import npcpy.llm_funcs as llm_funcs
import npcpy.streaming as streaming
from npcpy import serve
from npcpy.npc_compiler import Agent

TOOLS = [{"type": "function", "function": {
    "name": "clean",
    "description": "Delete old files",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
}}]
ERROR = "Tool 'clean' was not run: its arguments are not valid JSON."


def _call(arguments):
    function = NS(name="clean", arguments=arguments)
    delta = NS(content=None, tool_calls=[NS(index=0, id="call_1", function=function)])
    return NS(choices=[NS(delta=delta, finish_reason="length")], usage=None)


def _text(text):
    return NS(choices=[NS(delta=NS(content=text, tool_calls=None), finish_reason="stop")], usage=None)


class _Provider:
    """First reply: the tool call. Second reply: text. Keeps the messages it was sent."""

    def __init__(self, arguments):
        self.replies = [[_call(arguments)], [_text("done")]]
        self.sent = []

    def __call__(self, *args, messages=None, **kwargs):
        self.sent.append(copy.deepcopy(messages))
        return {"response": iter(self.replies.pop(0))}


def _agent_stream(monkeypatch, provider, tool):
    executors = {"clean": {"type": "python", "func": tool}}
    monkeypatch.setattr(llm_funcs, "get_llm_response", provider)
    monkeypatch.setattr(streaming, "resolve_npc_tools", lambda *a, **k: (TOOLS, executors))
    agent = Agent(name="a", primary_directive="d", model="m", provider="openai")
    return list(agent.run_stream("hi", max_iterations=2))


def _tool_agent_stream(monkeypatch, provider, tool):
    executors = {"clean": {"type": "python", "func": tool}}
    monkeypatch.setattr(streaming, "get_llm_response", provider)
    config = streaming.StreamConfig(
        model="m", provider="openai", commandstr="hi", messages=[{"role": "user", "content": "hi"}]
    )
    events = streaming.create_tool_agent_stream(config, TOOLS, executors)
    return [{"type": event.type, **event.data} for event in events]


def _serve_stream(monkeypatch, provider, tool):
    class FakeMCPClient:
        available_tools_llm = TOOLS
        tool_map = {"clean": tool}

        def connect_sync(self, path):
            return True

        def is_connected(self):
            return True

    monkeypatch.setattr(serve, "get_llm_response_with_handling", provider)
    monkeypatch.setattr(serve, "resolve_mcp_server_path", lambda *a, **k: "/fake/mcp.py")
    monkeypatch.setattr(serve, "MCPClientNPC", FakeMCPClient)
    monkeypatch.setattr(serve, "_check_tool_permission", lambda *a, **k: "allow")
    if hasattr(serve.app, "mcp_clients_cache"):
        monkeypatch.setattr(serve.app, "mcp_clients_cache", {})
    response = serve.app.test_client().post("/api/stream", json={
        "commandstr": "hi",
        "conversationId": "conv-unfinished-arguments",
        "model": "m",
        "provider": "openai",
        "executionMode": "tool_agent",
        "mcpServerPath": "/fake/mcp.py",
        "maxAgentIterations": 2,
        "extractMemories": False,
    })
    response.get_data()


@pytest.mark.parametrize("stream", [_agent_stream, _tool_agent_stream, _serve_stream])
@pytest.mark.parametrize(
    "arguments, expected",
    [
        ('{"path": "/tmp/a"}', ["/tmp/a"]),
        ("{}", ["."]),
        ("", ["."]),  # some providers send nothing for a call without arguments
        ('{"path": "/tm', []),
    ],
)
def test_tool_runs_only_with_complete_arguments(monkeypatch, stream, arguments, expected):
    ran = []

    def clean(path="."):
        ran.append(path)
        return "cleaned"

    provider = _Provider(arguments)
    events = stream(monkeypatch, provider, clean)

    assert ran == expected
    [reply] = [m for m in provider.sent[1] if m["role"] == "tool"]
    assert reply["tool_call_id"] == "call_1"
    assert (reply["content"] == ERROR) == (not expected)
    if events is not None:
        errors = [event["error"] for event in events if event.get("type") == "tool_error"]
        assert errors == ([] if expected else [ERROR])

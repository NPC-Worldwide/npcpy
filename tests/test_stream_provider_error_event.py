"""A provider error in the middle of a stream must reach the client.

Without an error event the response ends with a bare ``message_stop``, so a
truncated answer looks complete.
"""

import json
from types import SimpleNamespace as NS

from npcpy import serve, streaming


def _failing_stream():
    yield NS(
        id="c1",
        object="chat.completion.chunk",
        created=0,
        model="gpt-4o-mini",
        choices=[
            NS(
                index=0,
                finish_reason=None,
                delta=NS(content="par", role="assistant", tool_calls=None),
            )
        ],
        usage=None,
    )
    raise RuntimeError("rate limit exceeded")


def _fake_llm(*args, **kwargs):
    return {"response": _failing_stream()}


def test_api_stream_sends_error_before_message_stop(monkeypatch):
    monkeypatch.setattr(serve, "get_llm_response", _fake_llm)

    resp = serve.app.test_client().post(
        "/api/stream",
        json={
            "commandstr": "hi",
            "conversationId": "conv-stream-error",
            "model": "gpt-4o-mini",
            "provider": "openai",
            "executionMode": "chat",
            "extractMemories": False,
        },
    )
    events = [
        json.loads(line[len("data: ") :])
        for line in resp.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    types = [e.get("type") for e in events]

    assert "tool_error" in types, events
    assert "rate limit exceeded" in events[types.index("tool_error")]["error"]
    assert types[-1] == "message_stop"


def test_create_chat_stream_yields_error_before_message_stop(monkeypatch):
    monkeypatch.setattr(streaming, "get_llm_response", _fake_llm)
    config = streaming.StreamConfig(
        commandstr="hi", model="gpt-4o-mini", provider="openai"
    )

    events = list(streaming.create_chat_stream(config))

    assert [e.type for e in events] == ["content_delta", "tool_error", "message_stop"]
    assert "rate limit exceeded" in events[1].data["error"]

"""create_chat_stream must emit StreamEvent('usage', ...) when usage is reported."""
from types import SimpleNamespace as NS

import pytest

import npcpy.streaming as streaming
from npcpy.streaming import StreamConfig, create_chat_stream


def _openai_chunks():
    text = NS(choices=[NS(delta=NS(content="hello", tool_calls=None))], usage=None)
    usage = NS(choices=[], usage=NS(prompt_tokens=120, completion_tokens=15))
    return "openai", [text, usage]


def _ollama_chunks():
    text = NS(message={"content": "hello"}, prompt_eval_count=120, eval_count=15)
    return "ollama", [text]


@pytest.mark.parametrize("make_chunks", [_openai_chunks, _ollama_chunks])
def test_create_chat_stream_emits_usage_event(monkeypatch, make_chunks):
    provider, chunks = make_chunks()
    monkeypatch.setattr(
        streaming,
        "get_llm_response",
        lambda *a, **k: {"response": iter(chunks), "usage": {}},
    )
    cfg = StreamConfig(model="m", provider=provider, messages=[], commandstr="hi")
    events = list(create_chat_stream(cfg))

    types = [e.type for e in events]
    assert "usage" in types
    assert types.index("usage") < types.index("message_stop")
    usage = [e for e in events if e.type == "usage"][-1].data
    assert (usage["input_tokens"], usage["output_tokens"]) == (120, 15)


def test_create_chat_stream_handles_usage_only_dict_chunk(monkeypatch):
    chunks = [
        NS(choices=[NS(delta=NS(content="hi", tool_calls=None))], usage=None),
        {"type": "usage", "input_tokens": 50, "output_tokens": 12, "cost": 0.0025},
    ]
    monkeypatch.setattr(
        streaming,
        "get_llm_response",
        lambda *a, **k: {"response": iter(chunks), "usage": {}},
    )
    cfg = StreamConfig(model="m", provider="openai", messages=[], commandstr="hi")
    events = list(create_chat_stream(cfg))

    contents = [e.data["content"] for e in events if e.type == "content_delta"]
    assert contents == ["hi"]
    usage = [e for e in events if e.type == "usage"][-1].data
    assert usage == {"input_tokens": 50, "output_tokens": 12, "cost": 0.0025}


def test_create_chat_stream_emits_usage_for_non_stream_dict_response(monkeypatch):
    monkeypatch.setattr(
        streaming,
        "get_llm_response",
        lambda *a, **k: {
            "content": "hello",
            "usage": {"input_tokens": 7, "output_tokens": 3},
        },
    )
    cfg = StreamConfig(model="m", provider="openai", messages=[], commandstr="hi")
    events = list(create_chat_stream(cfg))

    usage = [e for e in events if e.type == "usage"][-1].data
    assert (usage["input_tokens"], usage["output_tokens"]) == (7, 3)


def test_create_chat_stream_npc_branch_requests_and_emits_usage():
    captured = {}

    class DummyNPC:
        def get_llm_response(self, *args, **kwargs):
            captured.update(kwargs)
            return {
                "response": iter([
                    NS(choices=[NS(delta=NS(content="ok", tool_calls=None))], usage=None),
                    NS(choices=[], usage=NS(prompt_tokens=40, completion_tokens=8)),
                ]),
                "usage": {},
            }

    cfg = StreamConfig(
        model="m", provider="openai", messages=[], commandstr="hi", npc=DummyNPC()
    )
    events = list(create_chat_stream(cfg))

    assert captured.get("include_usage") is True
    usage = [e for e in events if e.type == "usage"][-1].data
    assert (usage["input_tokens"], usage["output_tokens"]) == (40, 8)


def test_create_chat_stream_omits_usage_when_absent(monkeypatch):
    chunks = [NS(choices=[NS(delta=NS(content="hello", tool_calls=None))], usage=None)]
    monkeypatch.setattr(
        streaming,
        "get_llm_response",
        lambda *a, **k: {"response": iter(chunks), "usage": {}},
    )
    cfg = StreamConfig(model="m", provider="openai", messages=[], commandstr="hi")
    events = list(create_chat_stream(cfg))

    assert [e for e in events if e.type == "usage"] == []
    assert events[-1].type == "message_stop"

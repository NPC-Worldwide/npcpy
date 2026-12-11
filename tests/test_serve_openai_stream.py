"""POST /v1/chat/completions with stream=true must relay the model's text."""

import json
from types import SimpleNamespace as NS

import pytest

from npcpy import serve


def _litellm_chunk(text):
    return NS(choices=[NS(delta=NS(content=text))])


def _ollama_chunk(text):
    return NS(message=NS(content=text, role="assistant"))


@pytest.mark.parametrize(
    "make_chunk, provider",
    [(_litellm_chunk, "openai"), (_ollama_chunk, "ollama")],
)
def test_stream_relays_model_content(monkeypatch, tmp_path, make_chunk, provider):
    def fake_llm_response(prompt, **kwargs):
        return {
            "response": iter([make_chunk("Hel"), make_chunk("lo"), make_chunk(None)]),
            "messages": [],
        }

    monkeypatch.setattr(serve, "get_llm_response", fake_llm_response)

    resp = serve.app.test_client().post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "provider": provider,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers={"X-Current-Path": str(tmp_path)},
    )

    events = [
        line[len("data: ") :]
        for line in resp.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    content = [c["choices"][0]["delta"].get("content") for c in chunks]
    assert content == ["Hel", "lo", None]

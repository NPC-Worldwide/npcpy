"""/api/text_predict must skip the dict usage events that close a LiteLLM stream."""

import json
from types import SimpleNamespace as NS

from npcpy import serve


def _chunk(content):
    return NS(choices=[NS(delta=NS(content=content))])


def test_text_predict_ignores_usage_dict_chunk(monkeypatch):
    chunks = [
        _chunk("Hello "),
        _chunk("world"),
        {"type": "usage", "input_tokens": 3, "output_tokens": 2},
    ]
    monkeypatch.setattr(
        serve, "get_llm_response", lambda *a, **kw: {"response": iter(chunks)}
    )

    response = serve.app.test_client().post(
        "/api/text_predict",
        json={"text_content": "Say ", "model": "gpt-4o-mini", "provider": "openai"},
    )

    events = [
        line[len("data: ") :]
        for line in response.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    payloads = [json.loads(e) for e in events if e != "[DONE]"]
    assert [p for p in payloads if "error" in p] == []
    assert [p["choices"][0]["delta"]["content"] for p in payloads] == [
        "Hello ",
        "world",
    ]

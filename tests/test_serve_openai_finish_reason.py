"""POST /v1/chat/completions must say when the provider cut the reply short."""

import json
from types import SimpleNamespace as NS

import pytest

from npcpy import serve


def _litellm(reason):
    return NS(choices=[NS(delta=NS(content="Hel"), message=NS(content="Hel"), finish_reason=reason)])


def _llamacpp(reason):
    return {"choices": [{"delta": {"content": "Hel"}, "message": {"content": "Hel"}, "finish_reason": reason}]}


def _ollama(reason):
    return NS(message=NS(content="Hel", role="assistant"), done_reason=reason)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "raw, expected",
    [
        (_litellm("length"), "length"),
        (_litellm("content_filter"), "content_filter"),
        (_litellm("stop"), "stop"),
        (_llamacpp("length"), "length"),
        (_ollama("length"), "length"),
        (_ollama("stop"), "stop"),
        ("Hel", "stop"),  # some providers only keep the text
        (None, "stop"),
    ],
)
def test_finish_reason(monkeypatch, tmp_path, raw, expected, stream):
    def fake_llm_response(prompt, **kwargs):
        if stream:
            return {"response": iter([raw or "Hel"]), "messages": []}
        return {"response": "Hel", "raw_response": raw, "messages": []}

    monkeypatch.setattr(serve, "get_llm_response", fake_llm_response)

    resp = serve.app.test_client().post(
        "/v1/chat/completions",
        json={"model": "m", "stream": stream, "messages": [{"role": "user", "content": "hi"}]},
        headers={"X-Current-Path": str(tmp_path)},
    )

    if stream:
        events = [line[6:] for line in resp.get_data(as_text=True).splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        reasons = [json.loads(e)["choices"][0]["finish_reason"] for e in events[:-1]]
        assert reasons == [None, expected]
    else:
        assert resp.get_json()["choices"][0]["finish_reason"] == expected

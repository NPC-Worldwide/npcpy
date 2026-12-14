"""POST /v1/chat/completions without stream must report the provider's token usage."""

import pytest

from npcpy import serve


@pytest.mark.parametrize(
    "usage, expected",
    [
        (
            {"input_tokens": 11, "output_tokens": 7},
            {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        ),
        (None, {"prompt_tokens": -1, "completion_tokens": -1, "total_tokens": -1}),
    ],
)
def test_completion_reports_usage(monkeypatch, tmp_path, usage, expected):
    def fake_llm_response(prompt, **kwargs):
        result = {"response": "Hello", "messages": []}
        if usage:
            result["usage"] = usage
        return result

    monkeypatch.setattr(serve, "get_llm_response", fake_llm_response)

    resp = serve.app.test_client().post(
        "/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        headers={"X-Current-Path": str(tmp_path)},
    )

    assert resp.get_json()["usage"] == expected

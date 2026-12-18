"""OpenAI-compatible provider normalization tests for uberllm and straitly."""

from types import SimpleNamespace

import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response


def _fake_completion(captured):
    def _call(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    return _call


@pytest.mark.parametrize(
    "provider, model, expected_model, expected_base, env_url, env_key",
    [
        (
            "uberllm",
            "gpt-4o",
            "openai/gpt-4o",
            "https://api.martllm.com/v1",
            "UBERLLM_API_URL",
            "UBERLLM_API_KEY",
        ),
        (
            "straitly",
            "deepseek/deepseek-v4-1-flash-1017",
            "openai/deepseek/deepseek-v4-1-flash-1017",
            "https://api.straitly.ai/v1",
            "STRAITLY_API_URL",
            "STRAITLY_API_KEY",
        ),
        (
            "straitly",
            "custom/model",
            "openai/custom/model",
            "https://api.straitly.ai/v1",
            "STRAITLY_API_URL",
            "STRAITLY_API_KEY",
        ),
    ],
)
@pytest.mark.parametrize("entry", ["litellm", "llm"])
def test_named_providers_normalize_to_openai_with_api_base(
    monkeypatch, provider, model, expected_model, expected_base, env_url, env_key, entry
):
    monkeypatch.delenv(env_url, raising=False)
    monkeypatch.setenv(env_key, "sk-test-key")
    captured = []
    monkeypatch.setattr(response_module, "completion", _fake_completion(captured))

    if entry == "litellm":
        result = get_litellm_response("Hello", model=model, provider=provider)
    else:
        result = get_llm_response("Hello", model=model, provider=provider)

    assert result["response"] == "ok"
    assert len(captured) == 1
    assert captured[0]["model"] == expected_model
    assert captured[0]["api_base"] == expected_base
    assert captured[0]["api_key"] == "sk-test-key"

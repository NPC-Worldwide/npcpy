"""Tests for default model fallback in get_litellm_response for providers with defaults."""

from types import SimpleNamespace

import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response

PROVIDER_DEFAULTS = [
    ("trustedrouter", "deepseek/deepseek-v4-flash"),
    ("llmtr", "qwen/qwen3.8-flash"),
    ("morse", "deepseek/deepseek-v4.1-flash"),
    ("worldrouter", "claude-opus-5-5:value-lite"),
    ("atlara", "DeepSeek-V4.1-Flash"),
    ("impactrelay", "gpt-6.1-sol"),
    ("infron", "openai/gpt-4o-mini"),
    ("straitly", "deepseek/deepseek-v4-1-flash-1017"),
]


def _make_fake_completion(captured):
    def fake_completion(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None)
                )
            ]
        )

    return fake_completion


@pytest.mark.parametrize("provider,expected_model", PROVIDER_DEFAULTS)
@pytest.mark.parametrize("omitted_model", [None, ""])
def test_provider_uses_default_model_when_omitted(
    monkeypatch, provider, expected_model, omitted_model
):
    captured = []
    monkeypatch.setattr(response_module, "completion", _make_fake_completion(captured))

    result = get_litellm_response(
        prompt="hello",
        model=omitted_model,
        provider=provider,
        api_key="test-key",
    )

    assert result["response"] == "ok"
    assert len(captured) == 1
    assert captured[0]["model"].endswith(expected_model)


def test_explicit_model_is_preserved(monkeypatch):
    captured = []
    monkeypatch.setattr(response_module, "completion", _make_fake_completion(captured))

    result = get_litellm_response(
        prompt="hello",
        model="custom-model",
        provider="trustedrouter",
        api_key="test-key",
    )

    assert result["response"] == "ok"
    assert len(captured) == 1
    assert captured[0]["model"] == "openai/custom-model"


def test_missing_model_without_provider_default_still_raises():
    with pytest.raises(ValueError, match="No model specified"):
        get_litellm_response(
            prompt="hello",
            model=None,
            provider="openai",
            api_key="test-key",
        )

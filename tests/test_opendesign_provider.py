"""OpenDesign Router routing tests with an in-memory HTTP transport."""

import json
from types import SimpleNamespace

import httpx
import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.delenv("OPENDESIGN_API_URL", raising=False)
    monkeypatch.setenv("OPENDESIGN_API_KEY", "sk-amr-test")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")


@pytest.fixture
def requests_sent(monkeypatch):
    captured = []

    def handle_request(self, request):
        body = json.loads(request.content)
        captured.append((str(request.url), request.headers["authorization"], body))
        return httpx.Response(200, json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
        })

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    return captured


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
@pytest.mark.parametrize(
    "model",
    [
        None,
        "deepseek-v4.1-flash",
        "claude-sonnet-5.5",
        "gpt-6.2",
        "gemini-3.8-flash",
    ],
)
def test_chat_request(entry, model, requests_sent):
    result = entry("Say hello.", provider="opendesign", model=model, max_tokens=32)
    assert result["response"] == "Hello"
    [(url, authorization, body)] = requests_sent
    assert url == "https://amr-link.open-design.ai/v1/chat/completions"
    assert authorization == "Bearer sk-amr-test"
    assert body["model"] == (model or "deepseek-v4.1-flash")
    assert body.get("max_tokens") == 32 or body.get("max_completion_tokens") == 32


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_env_url_override(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("OPENDESIGN_API_URL", "https://env.example/v1")
    entry("Hi", provider="opendesign", model="claude-sonnet-5.5")
    [(url, authorization, body)] = requests_sent
    assert url == "https://env.example/v1/chat/completions"
    assert authorization == "Bearer sk-amr-test"
    assert body["model"] == "claude-sonnet-5.5"


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_explicit_connection_overrides_the_environment(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("OPENDESIGN_API_URL", "https://env.example/v1")
    entry("Hi", provider="opendesign", api_url="https://explicit.example/v1", api_key="explicit")
    [(url, authorization, _)] = requests_sent
    assert url == "https://explicit.example/v1/chat/completions"
    assert authorization == "Bearer explicit"


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
@pytest.mark.parametrize(
    "env_key, arg_key",
    [(None, None), ("", None), ("   ", None), (None, ""), (None, "   ")],
)
def test_rejects_missing_or_blank_key_before_completion(monkeypatch, entry, env_key, arg_key):
    if env_key is None:
        monkeypatch.delenv("OPENDESIGN_API_KEY")
    else:
        monkeypatch.setenv("OPENDESIGN_API_KEY", env_key)
    monkeypatch.setattr(response_module, "completion", lambda **kwargs: pytest.fail("unexpected completion"))
    with pytest.raises(ValueError, match="OPENDESIGN_API_KEY"):
        entry("Hello", provider="opendesign", api_key=arg_key)


def test_resolves_settings_only_from_matching_providers(monkeypatch):
    monkeypatch.setenv("OPENDESIGN_API_URL", "https://env.example/v1")
    other = SimpleNamespace(provider="openai", model="other", api_key="other", api_url="https://other.example")
    team = SimpleNamespace(
        provider="opendesign",
        model="claude-sonnet-5.5",
        api_key="team",
        api_url="https://team.example/v1",
    )
    assert resolve_model_provider(provider="opendesign", npc=other) == (
        "deepseek-v4.1-flash", "opendesign", "https://env.example/v1", "sk-amr-test"
    )
    assert resolve_model_provider(team=team) == (
        "claude-sonnet-5.5", "opendesign", "https://team.example/v1", "team"
    )
    assert resolve_model_provider(
        provider="opendesign",
        team=team,
        model="gpt-6.2",
        api_url="https://explicit.example/v1",
        api_key="explicit",
    ) == ("gpt-6.2", "opendesign", "https://explicit.example/v1", "explicit")


@pytest.mark.parametrize("base", ["opendesign", "bf16"])
def test_matrix_uses_the_key_resolved_for_each_provider(monkeypatch, requests_sent, base):
    monkeypatch.setenv("BF16_API_KEY", "bf16-test")
    monkeypatch.setenv("BF16_API_URL", "https://other.example/v1")
    result = get_llm_response(
        "Hello",
        provider=base,
        model="deepseek-v4.1-flash",
        matrix={"provider": ["opendesign", "bf16"]},
    )
    assert len(result["runs"]) == 2
    assert [(url, auth) for url, auth, _ in requests_sent] == [
        ("https://amr-link.open-design.ai/v1/chat/completions", "Bearer sk-amr-test"),
        ("https://other.example/v1/chat/completions", "Bearer bf16-test"),
    ]


@pytest.mark.parametrize("source", ["npc", "team"])
@pytest.mark.parametrize("model", [None, "specified"])
def test_switching_away_from_opendesign_keeps_connections_separate(monkeypatch, source, model):
    monkeypatch.setenv("BF16_API_KEY", "bf16-test")
    monkeypatch.setenv("BF16_API_URL", "https://other.example/v1")
    saved = SimpleNamespace(
        provider="opendesign",
        model="deepseek-v4.1-flash",
        api_key="saved-key",
        api_url="https://saved.example/v1",
    )
    expected = resolve_model_provider(provider="bf16", model=model)
    assert resolve_model_provider(provider="bf16", model=model, **{source: saved}) == expected

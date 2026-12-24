"""Scrokroad routing tests with an in-memory HTTP transport."""

import json
from types import SimpleNamespace

import httpx
import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.delenv("SCROKROAD_API_URL", raising=False)
    monkeypatch.setenv("SCROKROAD_API_KEY", "scrokroad-test")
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
        "qwen4-35b-uncensored",
        "glm-5.3-flash-uncensored",
        "kimi-k3.1-pro",
    ],
)
def test_chat_request(entry, model, requests_sent):
    result = entry("Say hello.", provider="scrokroad", model=model, max_tokens=32)
    assert result["response"] == "Hello"
    [(url, authorization, body)] = requests_sent
    assert url == "https://api.scrokroad.com/v1/chat/completions"
    assert authorization == "Bearer scrokroad-test"
    assert body["model"] == (model or "deepseek-v4.1-flash-uncensored")
    assert body["max_tokens"] == 32


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_env_url_override(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("SCROKROAD_API_URL", "https://env.example/v1")
    entry("Hi", provider="scrokroad", model="qwen4-35b-uncensored")
    [(url, authorization, body)] = requests_sent
    assert url == "https://env.example/v1/chat/completions"
    assert authorization == "Bearer scrokroad-test"
    assert body["model"] == "qwen4-35b-uncensored"


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_explicit_connection_overrides_the_environment(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("SCROKROAD_API_URL", "https://env.example/v1")
    entry("Hi", provider="scrokroad", api_url="https://explicit.example/v1", api_key="explicit")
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
        monkeypatch.delenv("SCROKROAD_API_KEY")
    else:
        monkeypatch.setenv("SCROKROAD_API_KEY", env_key)
    monkeypatch.setattr(response_module, "completion", lambda **kwargs: pytest.fail("unexpected completion"))
    with pytest.raises(ValueError, match="SCROKROAD_API_KEY"):
        entry("Hello", provider="scrokroad", api_key=arg_key)


def test_resolves_settings_only_from_matching_providers(monkeypatch):
    monkeypatch.setenv("SCROKROAD_API_URL", "https://env.example/v1")
    other = SimpleNamespace(provider="openai", model="other", api_key="other", api_url="https://other.example")
    team = SimpleNamespace(
        provider="scrokroad",
        model="qwen4-35b-uncensored",
        api_key="team",
        api_url="https://team.example/v1",
    )
    assert resolve_model_provider(provider="scrokroad", npc=other) == (
        "deepseek-v4.1-flash-uncensored", "scrokroad", "https://env.example/v1", "scrokroad-test"
    )
    assert resolve_model_provider(team=team) == (
        "qwen4-35b-uncensored", "scrokroad", "https://team.example/v1", "team"
    )
    assert resolve_model_provider(
        provider="scrokroad",
        team=team,
        model="glm-5.3-flash-uncensored",
        api_url="https://explicit.example/v1",
        api_key="explicit",
    ) == ("glm-5.3-flash-uncensored", "scrokroad", "https://explicit.example/v1", "explicit")


@pytest.mark.parametrize("base", ["scrokroad", "kunavo"])
def test_matrix_uses_the_key_resolved_for_each_provider(monkeypatch, requests_sent, base):
    monkeypatch.setenv("KUNAVO_API_KEY", "kunavo-test")
    monkeypatch.setenv("KUNAVO_API_URL", "https://other.example/v1")
    result = get_llm_response(
        "Hello",
        provider=base,
        model="deepseek-v4.1-flash-uncensored",
        matrix={"provider": ["scrokroad", "kunavo"]},
    )
    assert len(result["runs"]) == 2
    assert [(url, auth) for url, auth, _ in requests_sent] == [
        ("https://api.scrokroad.com/v1/chat/completions", "Bearer scrokroad-test"),
        ("https://other.example/v1/chat/completions", "Bearer kunavo-test"),
    ]


@pytest.mark.parametrize("source", ["npc", "team"])
@pytest.mark.parametrize("model", [None, "specified"])
def test_switching_away_from_scrokroad_keeps_connections_separate(monkeypatch, source, model):
    monkeypatch.setenv("AIRUB_API_KEY", "airub-test")
    monkeypatch.setenv("AIRUB_API_URL", "https://other.example/v1")
    saved = SimpleNamespace(
        provider="scrokroad",
        model="deepseek-v4.1-flash-uncensored",
        api_key="saved-key",
        api_url="https://saved.example/v1",
    )
    expected = resolve_model_provider(provider="airub", model=model)
    assert resolve_model_provider(provider="airub", model=model, **{source: saved}) == expected

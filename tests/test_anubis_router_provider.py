"""Anubis Router routing tests with an in-memory HTTP transport."""

import json
from types import SimpleNamespace

import httpx
import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.delenv("ANUBIS_ROUTER_API_URL", raising=False)
    monkeypatch.setenv("ANUBIS_ROUTER_API_KEY", "anubis-router-test")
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
        "qwen/qwen4-35b-abliterated",
        "z-ai/glm-5.3-flash-abliterated",
        "moonshotai/kimi-k3",
    ],
)
def test_chat_request(entry, model, requests_sent):
    result = entry("Say hello.", provider="anubisrouter", model=model, max_tokens=32)
    assert result["response"] == "Hello"
    [(url, authorization, body)] = requests_sent
    assert url == "https://api.anubisrouter.com/v1/chat/completions"
    assert authorization == "Bearer anubis-router-test"
    assert body["model"] == (model or "deepseek/deepseek-v4.1-flash")
    assert body["max_tokens"] == 32


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_env_url_override(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("ANUBIS_ROUTER_API_URL", "https://env.example/v1")
    entry("Hi", provider="anubisrouter", model="qwen/qwen4-35b-abliterated")
    [(url, authorization, body)] = requests_sent
    assert url == "https://env.example/v1/chat/completions"
    assert authorization == "Bearer anubis-router-test"
    assert body["model"] == "qwen/qwen4-35b-abliterated"


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_explicit_connection_overrides_the_environment(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("ANUBIS_ROUTER_API_URL", "https://env.example/v1")
    entry("Hi", provider="anubisrouter", api_url="https://explicit.example/v1", api_key="explicit")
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
        monkeypatch.delenv("ANUBIS_ROUTER_API_KEY")
    else:
        monkeypatch.setenv("ANUBIS_ROUTER_API_KEY", env_key)
    monkeypatch.setattr(response_module, "completion", lambda **kwargs: pytest.fail("unexpected completion"))
    with pytest.raises(ValueError, match="ANUBIS_ROUTER_API_KEY"):
        entry("Hello", provider="anubisrouter", api_key=arg_key)


def test_resolves_settings_only_from_matching_providers(monkeypatch):
    monkeypatch.setenv("ANUBIS_ROUTER_API_URL", "https://env.example/v1")
    other = SimpleNamespace(provider="openai", model="other", api_key="other", api_url="https://other.example")
    team = SimpleNamespace(
        provider="anubisrouter",
        model="qwen/qwen4-35b-abliterated",
        api_key="team",
        api_url="https://team.example/v1",
    )
    assert resolve_model_provider(provider="anubisrouter", npc=other) == (
        "deepseek/deepseek-v4.1-flash", "anubisrouter", "https://env.example/v1", "anubis-router-test"
    )
    assert resolve_model_provider(team=team) == (
        "qwen/qwen4-35b-abliterated", "anubisrouter", "https://team.example/v1", "team"
    )
    assert resolve_model_provider(
        provider="anubisrouter",
        team=team,
        model="z-ai/glm-5.3-flash-abliterated",
        api_url="https://explicit.example/v1",
        api_key="explicit",
    ) == ("z-ai/glm-5.3-flash-abliterated", "anubisrouter", "https://explicit.example/v1", "explicit")


@pytest.mark.parametrize("base", ["anubisrouter", "kunavo"])
def test_matrix_uses_the_key_resolved_for_each_provider(monkeypatch, requests_sent, base):
    monkeypatch.setenv("KUNAVO_API_KEY", "kunavo-test")
    monkeypatch.setenv("KUNAVO_API_URL", "https://other.example/v1")
    result = get_llm_response(
        "Hello",
        provider=base,
        model="deepseek/deepseek-v4.1-flash",
        matrix={"provider": ["anubisrouter", "kunavo"]},
    )
    assert len(result["runs"]) == 2
    assert [(url, auth) for url, auth, _ in requests_sent] == [
        ("https://api.anubisrouter.com/v1/chat/completions", "Bearer anubis-router-test"),
        ("https://other.example/v1/chat/completions", "Bearer kunavo-test"),
    ]


@pytest.mark.parametrize("source", ["npc", "team"])
@pytest.mark.parametrize("model", [None, "specified"])
def test_switching_away_from_anubis_router_keeps_connections_separate(monkeypatch, source, model):
    monkeypatch.setenv("AIRUB_API_KEY", "airub-test")
    monkeypatch.setenv("AIRUB_API_URL", "https://other.example/v1")
    saved = SimpleNamespace(
        provider="anubisrouter",
        model="deepseek/deepseek-v4.1-flash",
        api_key="saved-key",
        api_url="https://saved.example/v1",
    )
    expected = resolve_model_provider(provider="airub", model=model)
    assert resolve_model_provider(provider="airub", model=model, **{source: saved}) == expected

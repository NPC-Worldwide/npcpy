"""Kunavo routing tests with an in-memory HTTP transport."""

import json
from types import SimpleNamespace

import httpx
import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.delenv("KUNAVO_API_URL", raising=False)
    monkeypatch.setenv("KUNAVO_API_KEY", "kunavo-test")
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
@pytest.mark.parametrize("model", [None, "claude-sonnet-5-5"])
def test_chat_request(entry, model, requests_sent):
    result = entry("Say hello.", provider="kunavo", model=model, max_tokens=32)
    assert result["response"] == "Hello"
    [(url, authorization, body)] = requests_sent
    assert url == "https://api.kunavo.com/v1/chat/completions"
    assert authorization == "Bearer kunavo-test"
    assert body["model"] == (model or "claude-haiku-4-5")
    assert body["max_tokens"] == 32


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_explicit_connection_overrides_the_environment(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("KUNAVO_API_URL", "https://env.example/v1")
    entry("Hi", provider="kunavo", api_url="https://explicit.example/v1", api_key="explicit")
    [(url, authorization, _)] = requests_sent
    assert url == "https://explicit.example/v1/chat/completions"
    assert authorization == "Bearer explicit"


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
@pytest.mark.parametrize("key", [None, "", "   "])
def test_rejects_missing_key_before_completion(monkeypatch, entry, key):
    if key is None:
        monkeypatch.delenv("KUNAVO_API_KEY")
    else:
        monkeypatch.setenv("KUNAVO_API_KEY", key)
    monkeypatch.setattr(response_module, "completion", lambda **kwargs: pytest.fail("unexpected completion"))
    with pytest.raises(ValueError, match="KUNAVO_API_KEY"):
        entry("Hello", provider="kunavo")


def test_resolves_settings_only_from_matching_providers(monkeypatch):
    monkeypatch.setenv("KUNAVO_API_URL", "https://env.example/v1")
    other = SimpleNamespace(provider="openai", model="other", api_key="other", api_url="https://other.example")
    team = SimpleNamespace(provider="kunavo", model="claude-sonnet-5-5", api_key="team", api_url="https://team.example/v1")
    assert resolve_model_provider(provider="kunavo", npc=other) == (
        "claude-haiku-4-5", "kunavo", "https://env.example/v1", "kunavo-test"
    )
    assert resolve_model_provider(team=team) == (
        "claude-sonnet-5-5", "kunavo", "https://team.example/v1", "team"
    )
    assert resolve_model_provider(
        provider="kunavo", team=team, model="claude-haiku-4-5",
        api_url="https://explicit.example/v1", api_key="explicit",
    ) == ("claude-haiku-4-5", "kunavo", "https://explicit.example/v1", "explicit")


@pytest.mark.parametrize("base", ["kunavo", "airub"])
def test_matrix_uses_the_key_resolved_for_each_provider(monkeypatch, requests_sent, base):
    monkeypatch.setenv("AIRUB_API_KEY", "airub-test")
    monkeypatch.setenv("AIRUB_API_URL", "https://other.example/v1")
    result = get_llm_response(
        "Hello", provider=base, model="claude-sonnet-5-5",
        matrix={"provider": ["kunavo", "airub"]},
    )
    assert len(result["runs"]) == 2
    assert [(url, auth) for url, auth, _ in requests_sent] == [
        ("https://api.kunavo.com/v1/chat/completions", "Bearer kunavo-test"),
        ("https://other.example/v1/chat/completions", "Bearer airub-test"),
    ]


@pytest.mark.parametrize("source", ["npc", "team"])
@pytest.mark.parametrize("model", [None, "specified"])
def test_switching_away_from_kunavo_keeps_connections_separate(monkeypatch, source, model):
    monkeypatch.setenv("AIRUB_API_KEY", "airub-test")
    monkeypatch.setenv("AIRUB_API_URL", "https://other.example/v1")
    saved = SimpleNamespace(provider="kunavo", model="claude-haiku-4-5",
                            api_key="saved-key", api_url="https://saved.example/v1")
    expected = resolve_model_provider(provider="airub", model=model)
    assert resolve_model_provider(provider="airub", model=model, **{source: saved}) == expected

"""Voight routing tests with an in-memory HTTP transport."""

import json
from types import SimpleNamespace

import httpx
import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.delenv("VOIGHT_API_URL", raising=False)
    monkeypatch.setenv("VOIGHT_API_KEY", "voight-test")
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
        "z-ai/glm-5.4",
        "openai/gpt-oss-20b",
        "qwen/qwen4-35b-a3b",
    ],
)
def test_chat_request(entry, model, requests_sent):
    result = entry("Say hello.", provider="voight", model=model, max_tokens=32)
    assert result["response"] == "Hello"
    [(url, authorization, body)] = requests_sent
    assert url == "https://gateway.voight.xyz/v1/chat/completions"
    assert authorization == "Bearer voight-test"
    assert body["model"] == (model or "qwen/qwen3.8-27b")
    assert body["max_tokens"] == 32


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_env_url_override(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("VOIGHT_API_URL", "https://env.example/v1")
    entry("Hi", provider="voight", model="z-ai/glm-5.4")
    [(url, authorization, body)] = requests_sent
    assert url == "https://env.example/v1/chat/completions"
    assert authorization == "Bearer voight-test"
    assert body["model"] == "z-ai/glm-5.4"


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_explicit_connection_overrides_the_environment(entry, requests_sent, monkeypatch):
    monkeypatch.setenv("VOIGHT_API_URL", "https://env.example/v1")
    entry("Hi", provider="voight", api_url="https://explicit.example/v1", api_key="explicit")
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
        monkeypatch.delenv("VOIGHT_API_KEY")
    else:
        monkeypatch.setenv("VOIGHT_API_KEY", env_key)
    monkeypatch.setattr(response_module, "completion", lambda **kwargs: pytest.fail("unexpected completion"))
    with pytest.raises(ValueError, match="VOIGHT_API_KEY"):
        entry("Hello", provider="voight", api_key=arg_key)


def test_resolves_settings_only_from_matching_providers(monkeypatch):
    monkeypatch.setenv("VOIGHT_API_URL", "https://env.example/v1")
    other = SimpleNamespace(provider="openai", model="other", api_key="other", api_url="https://other.example")
    team = SimpleNamespace(
        provider="voight",
        model="z-ai/glm-5.4",
        api_key="team",
        api_url="https://team.example/v1",
    )
    assert resolve_model_provider(provider="voight", npc=other) == (
        "qwen/qwen3.8-27b", "voight", "https://env.example/v1", "voight-test"
    )
    assert resolve_model_provider(team=team) == (
        "z-ai/glm-5.4", "voight", "https://team.example/v1", "team"
    )
    assert resolve_model_provider(
        provider="voight",
        team=team,
        model="openai/gpt-oss-20b",
        api_url="https://explicit.example/v1",
        api_key="explicit",
    ) == ("openai/gpt-oss-20b", "voight", "https://explicit.example/v1", "explicit")


@pytest.mark.parametrize("base", ["voight", "kunavo"])
def test_matrix_uses_the_key_resolved_for_each_provider(monkeypatch, requests_sent, base):
    monkeypatch.setenv("KUNAVO_API_KEY", "kunavo-test")
    monkeypatch.setenv("KUNAVO_API_URL", "https://other.example/v1")
    result = get_llm_response(
        "Hello",
        provider=base,
        model="qwen/qwen3.8-27b",
        matrix={"provider": ["voight", "kunavo"]},
    )
    assert len(result["runs"]) == 2
    assert [(url, auth) for url, auth, _ in requests_sent] == [
        ("https://gateway.voight.xyz/v1/chat/completions", "Bearer voight-test"),
        ("https://other.example/v1/chat/completions", "Bearer kunavo-test"),
    ]


@pytest.mark.parametrize("source", ["npc", "team"])
@pytest.mark.parametrize("model", [None, "specified"])
def test_switching_away_from_voight_keeps_connections_separate(monkeypatch, source, model):
    monkeypatch.setenv("AIRUB_API_KEY", "airub-test")
    monkeypatch.setenv("AIRUB_API_URL", "https://other.example/v1")
    saved = SimpleNamespace(
        provider="voight",
        model="qwen/qwen3.8-27b",
        api_key="saved-key",
        api_url="https://saved.example/v1",
    )
    expected = resolve_model_provider(provider="airub", model=model)
    assert resolve_model_provider(provider="airub", model=model, **{source: saved}) == expected

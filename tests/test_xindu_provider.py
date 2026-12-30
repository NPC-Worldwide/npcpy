"""Exercise Xindu routing through LiteLLM without using a live key."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import ollama
import pytest

from npcpy import npc_sysenv
from npcpy.gen import response
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.delenv("XINDU_API_URL", raising=False)
    monkeypatch.setenv("XINDU_API_KEY", "xindu-test")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")


@pytest.fixture
def sent(monkeypatch):
    requests = []

    def capture(self, request):
        model = json.loads(request.content)["model"]
        requests.append((str(request.url), request.headers["authorization"], model))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", capture)
    return requests


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
@pytest.mark.parametrize("model", [None, "claude-opus-5-6", "gemini-4-argon"])
def test_chat(entry, model, sent):
    assert entry("Hi", provider="xindu", model=model)["response"] == "ok"
    assert sent == [
        (
            "https://xindu.xyz/v1/chat/completions",
            "Bearer xindu-test",
            model or "gpt-6.3-astra",
        )
    ]


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_key_stops_before_dispatch(monkeypatch, entry, key):
    if key is None:
        monkeypatch.delenv("XINDU_API_KEY")
    else:
        monkeypatch.setenv("XINDU_API_KEY", key)
    completion = Mock()
    monkeypatch.setattr(response, "completion", completion)
    with pytest.raises(ValueError, match="XINDU_API_KEY"):
        entry("Hi", provider="xindu")
    completion.assert_not_called()


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_explicit_overrides(monkeypatch, entry, sent):
    monkeypatch.setenv("XINDU_API_URL", "https://env.example/v1")
    entry("Hi", provider="xindu", api_url="https://test.example/v1", api_key="own")
    assert sent == [
        ("https://test.example/v1/chat/completions", "Bearer own", "gpt-6.3-astra")
    ]
    with pytest.raises(ValueError, match="XINDU_API_KEY"):
        entry("Hi", provider="xindu", api_key="")


@pytest.mark.parametrize("source", ["npc", "team"])
def test_only_use_saved_settings_for_matching_provider(source):
    saved = SimpleNamespace(
        provider="xindu",
        model="gemini-4-argon",
        api_key="saved",
        api_url="https://saved.example/v1",
    )
    assert resolve_model_provider(**{source: saved}) == (
        saved.model,
        saved.provider,
        saved.api_url,
        saved.api_key,
    )
    assert resolve_model_provider(
        provider="openai", **{source: saved}
    ) == resolve_model_provider(provider="openai")
    saved.provider = "openai"
    assert resolve_model_provider(provider="xindu", **{source: saved}) == (
        "gpt-6.3-astra",
        "xindu",
        "https://xindu.xyz/v1",
        "xindu-test",
    )


def test_matrix_keeps_keys_separate(monkeypatch, sent):
    monkeypatch.setenv("SIDEHOP_API_URL", "https://other.example/v1")
    monkeypatch.setenv("SIDEHOP_API_KEY", "other")
    get_llm_response(
        "Hi",
        provider="xindu",
        model="gpt-6.3-astra",
        matrix={"provider": ["xindu", "sidehop"]},
    )
    assert [auth for _, auth, _ in sent] == ["Bearer xindu-test", "Bearer other"]


@pytest.fixture
def catalog(monkeypatch):
    litellm = SimpleNamespace(
        utils=SimpleNamespace(refresh_model_cost_map=lambda: None),
        model_cost={},
        open_ai_chat_completion_models={"gpt-6.3-astra"},
    )
    monkeypatch.setitem(sys.modules, "litellm", litellm)
    monkeypatch.setattr(ollama, "list", lambda: SimpleNamespace(models=[]))
    remote = Mock()
    remote.return_value.json.return_value = {
        "data": [{"id": "gpt-6.3-astra"}, {"id": "gemini-4-argon"}]
    }

    def get(url, **kwargs):
        if url.startswith("http://127.0.0.1:"):
            return SimpleNamespace(ok=False)
        return remote(url, **kwargs)

    monkeypatch.setattr(npc_sysenv.requests, "get", get)
    return remote


def test_discovery_preserves_existing_routes(tmp_path, catalog):
    (tmp_path / ".env").write_text("XINDU_API_URL=https://project.example/v1")
    models = npc_sysenv.get_locally_available_models(str(tmp_path))
    catalog.assert_called_once_with(
        "https://xindu.xyz/v1/models",
        headers={"Authorization": "Bearer xindu-test"},
        timeout=3.5,
    )
    assert models["gpt-6.3-astra"] == "openai"
    assert models["gemini-4-argon"] == "xindu"


@pytest.mark.parametrize("key", [None, "", "  "])
def test_no_discovery_without_a_key(monkeypatch, key, tmp_path, catalog):
    if key is None:
        monkeypatch.delenv("XINDU_API_KEY")
    else:
        monkeypatch.setenv("XINDU_API_KEY", key)
    assert npc_sysenv.fetch_xindu_models() == []
    npc_sysenv.get_locally_available_models(str(tmp_path))
    catalog.assert_not_called()


def test_project_credentials(tmp_path, catalog):
    (tmp_path / ".env").write_text(
        "XINDU_API_KEY=project\nXINDU_API_URL=https://project.example/v1/"
    )
    npc_sysenv.get_locally_available_models(str(tmp_path))
    catalog.assert_called_once_with(
        "https://project.example/v1/models",
        headers={"Authorization": "Bearer project"},
        timeout=3.5,
    )


def test_airplane_mode_and_failed_discovery(tmp_path, catalog):
    npc_sysenv.get_locally_available_models(str(tmp_path), airplane_mode=True)
    catalog.assert_not_called()
    catalog.return_value.json.return_value = {"error": {"message": "denied"}}
    models = npc_sysenv.get_locally_available_models(str(tmp_path))
    catalog.assert_called_once()
    assert "xindu" not in models.values()

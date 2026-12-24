"""Rapid-MLX routing and discovery tests without a running server."""

import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from npcpy import npc_sysenv
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response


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
def test_chat_goes_to_local_server(entry, requests_sent, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = entry("Say hello.", provider="rapid-mlx", model="mlx-community/Qwen3.5-4B-MLX-4bit")
    assert result["response"] == "Hello"
    [(url, authorization, body)] = requests_sent
    assert url == "http://127.0.0.1:8000/v1/chat/completions"
    assert authorization == "Bearer rapid-mlx"
    assert body["model"] == "mlx-community/Qwen3.5-4B-MLX-4bit"


@pytest.mark.parametrize("entry", [get_llm_response, get_litellm_response])
def test_explicit_connection_wins(entry, requests_sent):
    entry("Hi", provider="rapid-mlx", model="m", api_url="http://127.0.0.1:8001/v1", api_key="secret")
    [(url, authorization, _)] = requests_sent
    assert url == "http://127.0.0.1:8001/v1/chat/completions"
    assert authorization == "Bearer secret"


def test_discovery_tells_rapid_mlx_from_omlx_on_port_8000(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(npc_sysenv, "get_models_dir", lambda: str(tmp_path / "models"))
    monkeypatch.setitem(sys.modules, "ollama", None)
    port_8000 = {"data": [
        {"id": "mlx-community/Qwen3.5-4B-MLX-4bit", "object": "model", "owned_by": "rapid-mlx"},
        {"id": "Qwen3-8B-4bit", "object": "model", "owned_by": "omlx"},
    ]}

    def fake_get(url, timeout=None, **kwargs):
        if url == "http://127.0.0.1:8000/v1/models":
            return SimpleNamespace(ok=True, json=lambda: port_8000)
        raise ConnectionError(url)

    import requests
    monkeypatch.setattr(requests, "get", fake_get)
    models = npc_sysenv.get_locally_available_models(str(tmp_path), airplane_mode=True)
    assert models["mlx-community/Qwen3.5-4B-MLX-4bit"] == "rapid-mlx"
    assert models["Qwen3-8B-4bit"] == "omlx"

"""A scheme-less OLLAMA_HOST must still produce a usable HTTP URL."""

from unittest.mock import MagicMock

import pytest

from npcpy.gen import decision


@pytest.fixture
def http(monkeypatch):
    monkeypatch.delenv("NPCPY_OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(decision, "HAS_OLLAMA", False)
    fake = MagicMock()
    fake.get.return_value.json.return_value = {"data": [{"id": "nimble"}]}
    fake.post.return_value.json.return_value = {"capabilities": ["decision"]}
    monkeypatch.setattr(decision, "requests", fake)
    return fake


@pytest.mark.parametrize(
    "host, base",
    [
        ("127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("gpu-box", "http://gpu-box:11434"),
        ("http://proxy.local", "http://proxy.local"),
        ("https://ollama.example.com/", "https://ollama.example.com"),
    ],
)
def test_list_decision_models_uses_ollama_host(http, monkeypatch, host, base):
    monkeypatch.setenv("OLLAMA_HOST", host)

    decision.list_decision_models()

    assert http.get.call_args.args[0] == f"{base}/v1/models"
    assert http.post.call_args.args[0] == f"{base}/api/show"


@pytest.mark.parametrize("env", ["OLLAMA_HOST", "NPCPY_OLLAMA_BASE_URL"])
def test_get_ollama_decision_adds_missing_scheme(http, monkeypatch, env):
    monkeypatch.setenv(env, "127.0.0.1:11434")
    http.post.return_value.json.return_value = {"answers": {"default": {"type": "choice", "choice": "a"}}}

    decision.get_ollama_decision("pick one", "nimble", criteria={"a": "first", "b": "second"})

    assert http.post.call_args.args[0] == "http://127.0.0.1:11434/v1/systemone"

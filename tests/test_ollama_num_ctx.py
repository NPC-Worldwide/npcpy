"""OLLAMA_NUM_CTX parsing in get_ollama_response must tolerate non-numeric values."""

from typing import ClassVar

import pytest

from npcpy.gen import response as response_module


class _FakeClient:
    calls: ClassVar[list] = []

    def __init__(self, **kwargs):
        pass

    def chat(self, **kwargs):
        type(self).calls.append(kwargs)
        return {"message": {"role": "assistant", "content": "ok"}}


@pytest.fixture
def fake_ollama(monkeypatch):
    _FakeClient.calls = []

    class _FakeOllama:
        Client = _FakeClient

    monkeypatch.setattr(response_module, "ollama", _FakeOllama)
    monkeypatch.setattr(response_module, "HAS_OLLAMA", True)
    return _FakeClient


def _call_options(fake, **kwargs):
    response_module.get_ollama_response(
        prompt="hi", model="llama3.2:latest", messages=[], **kwargs
    )
    return fake.calls[-1]["options"]


@pytest.mark.parametrize("raw_value", ["", "   ", "32k", "auto", "0", "-1024"])
def test_invalid_or_non_positive_env_num_ctx_falls_back_to_default(
    fake_ollama, monkeypatch, raw_value
):
    monkeypatch.setenv("OLLAMA_NUM_CTX", raw_value)

    options = _call_options(fake_ollama)

    assert options["num_ctx"] == 32768


@pytest.mark.parametrize("raw_value", ["", "invalid", "0"])
def test_invalid_env_num_ctx_falls_back_to_kwarg(fake_ollama, monkeypatch, raw_value):
    monkeypatch.setenv("OLLAMA_NUM_CTX", raw_value)

    options = _call_options(fake_ollama, num_ctx=4096)

    assert options["num_ctx"] == 4096


def test_valid_env_num_ctx_overrides_default_and_kwarg(fake_ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")

    options = _call_options(fake_ollama, num_ctx=4096)

    assert options["num_ctx"] == 8192


def test_unset_env_num_ctx_uses_kwarg_or_default(fake_ollama, monkeypatch):
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)

    assert _call_options(fake_ollama)["num_ctx"] == 32768
    assert _call_options(fake_ollama, num_ctx=16384)["num_ctx"] == 16384

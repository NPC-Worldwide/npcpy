"""Infron settings and the model ID actually sent by LiteLLM."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


def test_provider_switch_does_not_mix_credentials(monkeypatch):
    monkeypatch.delenv("INFRON_API_URL", raising=False)
    monkeypatch.setenv("INFRON_API_KEY", "env-key")
    npc = SimpleNamespace(provider="openai", model="gpt-4o",
                          api_url="https://other.test/v1", api_key="other-key")
    assert resolve_model_provider(npc=npc, provider="infron") == (
        "openai/gpt-4o-mini", "infron", "https://llm.onerouter.pro/v1", "env-key"
    )
    npc.provider = "infron"
    assert resolve_model_provider(npc=npc, provider="openai", model="gpt-4o") == (
        "gpt-4o", "openai", None, None
    )


def test_matching_profile_and_explicit_overrides(monkeypatch):
    monkeypatch.setenv("INFRON_API_KEY", "env-key")
    monkeypatch.setenv("INFRON_API_URL", "https://env.test/v1")
    profile = SimpleNamespace(provider="infron", model="vendor/chat",
                              api_url="https://profile.test/v1", api_key="profile-key")
    assert resolve_model_provider(team=profile) == (
        "vendor/chat", "infron", "https://profile.test/v1", "profile-key"
    )
    assert resolve_model_provider(
        team=profile, provider="infron", model="other/chat",
        api_url="https://override.test/v1", api_key="explicit"
    ) == ("other/chat", "infron", "https://override.test/v1", "explicit")


@pytest.mark.parametrize("ask", [get_llm_response, get_litellm_response])
def test_missing_infron_key(monkeypatch, ask):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.delenv("INFRON_API_KEY", raising=False)
    with pytest.raises(ValueError, match="INFRON_API_KEY"):
        ask("Hello", provider="infron")


@pytest.mark.parametrize("ask", [get_llm_response, get_litellm_response])
@pytest.mark.parametrize("model", [None, "openai/gpt-4.1-mini", "vendor/chat"])
def test_vendor_id_on_wire(monkeypatch, ask, model):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], body["model"]))
            data = json.dumps({
                "id": "chatcmpl-local", "object": "chat.completion", "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("INFRON_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("INFRON_API_KEY", "local-key")
            result = ask("Hello", provider="infron", model=model)
        finally:
            server.shutdown()
            thread.join()

    assert result["response"] == "ok"
    assert seen == [("/v1/chat/completions", "Bearer local-key", model or "openai/gpt-4o-mini")]

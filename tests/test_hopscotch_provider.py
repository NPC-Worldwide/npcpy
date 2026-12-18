"""Hopscotch provider resolution and OpenAI-compatible routing tests."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


@pytest.fixture
def hopscotch_capture_server():
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            captured.append((self.path, self.headers.get("Authorization"), body.get("model")))
            data = json.dumps({
                "id": "chatcmpl-hopscotch-local",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", captured
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class TestHopscotchRouting:
    """Test Hopscotch provider resolution and request routing."""

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("HOPSCOTCH_API_URL", raising=False)
        monkeypatch.setenv("HOPSCOTCH_API_KEY", "hs-test-key")
        m, p, url, key = resolve_model_provider(provider="hopscotch")
        assert (m, p) == ("z-ai/glm-5.3", "hopscotch")
        assert url == "https://api.hopscotchlabs.ai/v1"
        assert key == "hs-test-key"

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("HOPSCOTCH_API_URL", raising=False)
        monkeypatch.setenv("HOPSCOTCH_API_KEY", "hs-test-key")
        m, p, url, key = resolve_model_provider(model="moonshot-kimi/kimi-k3.1-pro", provider="hopscotch")
        assert (m, p) == ("moonshot-kimi/kimi-k3.1-pro", "hopscotch")
        assert url == "https://api.hopscotchlabs.ai/v1"
        assert key == "hs-test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("HOPSCOTCH_API_URL", "https://example.test/v1")
        monkeypatch.setenv("HOPSCOTCH_API_KEY", "hs-env-key")
        _, p, url, key = resolve_model_provider(model="z-ai/glm-5.3", provider="hopscotch")
        assert p == "hopscotch"
        assert url == "https://example.test/v1"
        assert key == "hs-env-key"

    def test_explicit_args_override_env(self, monkeypatch):
        monkeypatch.setenv("HOPSCOTCH_API_URL", "https://env.test/v1")
        monkeypatch.setenv("HOPSCOTCH_API_KEY", "hs-env")
        _, p, url, key = resolve_model_provider(
            model="anthropic/claude-sonnet-5-5",
            provider="hopscotch",
            api_url="https://explicit.test/v1",
            api_key="hs-explicit",
        )
        assert p == "hopscotch"
        assert url == "https://explicit.test/v1"
        assert key == "hs-explicit"

    @pytest.mark.parametrize("env_key, arg_key", [(None, None), ("", None), (None, "")])
    def test_missing_or_blank_key_does_not_fall_back_to_openai_credentials(self, monkeypatch, env_key, arg_key):
        if env_key is None:
            monkeypatch.delenv("HOPSCOTCH_API_KEY", raising=False)
        else:
            monkeypatch.setenv("HOPSCOTCH_API_KEY", env_key)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="HOPSCOTCH_API_KEY"):
            get_llm_response("Hello", model="z-ai/glm-5.3", provider="hopscotch", api_key=arg_key)
        assert calls == []

    @pytest.mark.parametrize("entry", ["llm", "litellm"])
    @pytest.mark.parametrize(
        "model, expected",
        [
            (None, "z-ai/glm-5.3"),
            ("z-ai/glm-5.3", "z-ai/glm-5.3"),
            ("moonshot-kimi/kimi-k3.1-pro", "moonshot-kimi/kimi-k3.1-pro"),
            ("anthropic/claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"),
        ],
    )
    def test_sends_openai_compatible_request(self, monkeypatch, hopscotch_capture_server, entry, model, expected):
        base_url, captured = hopscotch_capture_server
        monkeypatch.setenv("HOPSCOTCH_API_URL", base_url)
        monkeypatch.setenv("HOPSCOTCH_API_KEY", "hs-test-key")
        if entry == "llm":
            result = get_llm_response("Hello", model=model, provider="hopscotch")
        else:
            result = get_litellm_response("Hello", model=model, provider="hopscotch")

        assert result["response"] == "ok"
        assert captured == [("/v1/chat/completions", "Bearer hs-test-key", expected)]

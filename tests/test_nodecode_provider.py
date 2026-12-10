"""Nodecode provider resolution, discovery, and OpenAI-compatible routing tests."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


@pytest.fixture
def nodecode_capture_server():
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            captured.append((self.path, self.headers.get("Authorization"), body.get("model")))
            data = json.dumps({
                "id": "chatcmpl-nodecode-local",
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


class TestNodecodeRouting:
    """Test Nodecode provider resolution and request routing."""

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("NODECODE_API_URL", raising=False)
        monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test-key")
        m, p, url, key = resolve_model_provider(provider="nodecode")
        assert (m, p) == ("nodecode-cyber-v1", "nodecode")
        assert url == "https://api.nodecode.ai/v1"
        assert key == "sk-nc-test-key"

    def test_resolve_inferred_provider_from_model_name(self, monkeypatch):
        monkeypatch.delenv("NODECODE_API_URL", raising=False)
        monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test-key")
        m, p, url, key = resolve_model_provider(model="nodecode-cyber-v1")
        assert (m, p) == ("nodecode-cyber-v1", "nodecode")
        assert url == "https://api.nodecode.ai/v1"
        assert key == "sk-nc-test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("NODECODE_API_URL", "https://example.test/v1")
        monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-env-key")
        m, p, url, key = resolve_model_provider(model="nodecode-cyber-v1", provider="nodecode")
        assert (m, p) == ("nodecode-cyber-v1", "nodecode")
        assert url == "https://example.test/v1"
        assert key == "sk-nc-env-key"

    def test_explicit_args_override_env(self, monkeypatch):
        monkeypatch.setenv("NODECODE_API_URL", "https://env.test/v1")
        monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-env")
        _, p, url, key = resolve_model_provider(
            model="nodecode-decide-v1",
            provider="nodecode",
            api_url="https://explicit.test/v1",
            api_key="sk-nc-explicit",
        )
        assert p == "nodecode"
        assert url == "https://explicit.test/v1"
        assert key == "sk-nc-explicit"

    @pytest.mark.parametrize("env_key, arg_key", [(None, None), ("", None), (None, "")])
    def test_missing_or_blank_key_does_not_fall_back_to_openai_credentials(self, monkeypatch, env_key, arg_key):
        if env_key is None:
            monkeypatch.delenv("NODECODE_API_KEY", raising=False)
        else:
            monkeypatch.setenv("NODECODE_API_KEY", env_key)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="NODECODE_API_KEY"):
            get_llm_response("Hello", model="nodecode-cyber-v1", provider="nodecode", api_key=arg_key)
        assert calls == []

    @pytest.mark.parametrize("entry", ["llm", "litellm"])
    @pytest.mark.parametrize(
        "model, provider, expected",
        [
            (None, "nodecode", "nodecode-cyber-v1"),
            ("nodecode-cyber-v1", "nodecode", "nodecode-cyber-v1"),
            ("nodecode-decide-v1", "nodecode", "nodecode-decide-v1"),
        ],
    )
    def test_sends_openai_compatible_request(self, monkeypatch, nodecode_capture_server, entry, model, provider, expected):
        base_url, captured = nodecode_capture_server
        monkeypatch.setenv("NODECODE_API_URL", base_url)
        monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test-key")
        if entry == "llm":
            result = get_llm_response("Hello", model=model, provider=provider)
        else:
            result = get_litellm_response("Hello", model=model, provider=provider)

        assert result["response"] == "ok"
        assert captured == [("/v1/chat/completions", "Bearer sk-nc-test-key", expected)]

    def test_inferred_model_routes_without_explicit_provider(self, monkeypatch, nodecode_capture_server):
        base_url, captured = nodecode_capture_server
        monkeypatch.setenv("NODECODE_API_URL", base_url)
        monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-inferred-key")
        result = get_llm_response("Hello", model="nodecode-cyber-v1")
        assert result["response"] == "ok"
        assert captured == [("/v1/chat/completions", "Bearer sk-nc-inferred-key", "nodecode-cyber-v1")]

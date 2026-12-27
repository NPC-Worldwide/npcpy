"""HaryAI provider tests: chat resolution and routing, image endpoint and key."""

import json
import sys
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import Mock

import pytest

from npcpy.gen import image_gen
from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response
from npcpy.llm_funcs import get_llm_response, resolve_model_provider


@pytest.fixture
def haryai_capture_server():
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            captured.append((self.path, self.headers.get("Authorization"), body.get("model")))
            data = json.dumps({
                "id": "chatcmpl-haryai-local",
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


class TestHaryAIRouting:
    """Test HaryAI provider resolution and request routing."""

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("HARYAI_API_URL", raising=False)
        monkeypatch.setenv("HARYAI_API_KEY", "haryai-test-key")
        m, p, url, key = resolve_model_provider(provider="haryai")
        assert (m, p) == ("deepseek-flash", "haryai")
        assert url == "https://api.haryai.com/v1"
        assert key == "haryai-test-key"

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("HARYAI_API_URL", raising=False)
        monkeypatch.setenv("HARYAI_API_KEY", "haryai-test-key")
        m, p, url, key = resolve_model_provider(model="kimi-k3.1-pro", provider="haryai")
        assert (m, p) == ("kimi-k3.1-pro", "haryai")
        assert url == "https://api.haryai.com/v1"
        assert key == "haryai-test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("HARYAI_API_URL", "https://example.test/v1")
        monkeypatch.setenv("HARYAI_API_KEY", "haryai-env-key")
        _, p, url, key = resolve_model_provider(model="deepseek-flash", provider="haryai")
        assert p == "haryai"
        assert url == "https://example.test/v1"
        assert key == "haryai-env-key"

    def test_explicit_args_override_env(self, monkeypatch):
        monkeypatch.setenv("HARYAI_API_URL", "https://env.test/v1")
        monkeypatch.setenv("HARYAI_API_KEY", "haryai-env")
        _, p, url, key = resolve_model_provider(
            model="claude-sonnet-5-6",
            provider="haryai",
            api_url="https://explicit.test/v1",
            api_key="haryai-explicit",
        )
        assert p == "haryai"
        assert url == "https://explicit.test/v1"
        assert key == "haryai-explicit"

    @pytest.mark.parametrize("env_key, arg_key", [(None, None), ("", None), (None, "")])
    def test_missing_or_blank_key_does_not_fall_back_to_openai_credentials(self, monkeypatch, env_key, arg_key):
        if env_key is None:
            monkeypatch.delenv("HARYAI_API_KEY", raising=False)
        else:
            monkeypatch.setenv("HARYAI_API_KEY", env_key)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="HARYAI_API_KEY"):
            get_llm_response("Hello", model="deepseek-flash", provider="haryai", api_key=arg_key)
        assert calls == []

    @pytest.mark.parametrize("entry", ["llm", "litellm"])
    @pytest.mark.parametrize(
        "model, expected",
        [
            (None, "deepseek-flash"),
            ("deepseek-flash", "deepseek-flash"),
            ("kimi-k3.1-pro", "kimi-k3.1-pro"),
            ("claude-sonnet-5-6", "claude-sonnet-5-6"),
        ],
    )
    def test_sends_openai_compatible_request(self, monkeypatch, haryai_capture_server, entry, model, expected):
        base_url, captured = haryai_capture_server
        monkeypatch.setenv("HARYAI_API_URL", base_url)
        monkeypatch.setenv("HARYAI_API_KEY", "haryai-test-key")
        if entry == "llm":
            result = get_llm_response("Hello", model=model, provider="haryai")
        else:
            result = get_litellm_response("Hello", model=model, provider="haryai")

        assert result["response"] == "ok"
        assert captured == [("/v1/chat/completions", "Bearer haryai-test-key", expected)]


@pytest.fixture
def haryai_client(monkeypatch):
    seen = {}
    images = Mock()
    images.generate.return_value = types.SimpleNamespace(data=[])

    def client(**kwargs):
        seen.update(kwargs)
        return types.SimpleNamespace(images=images)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=client))
    monkeypatch.delenv("HARYAI_API_URL", raising=False)
    return seen, images


def test_generate_image_haryai_uses_its_own_endpoint_and_key(haryai_client, monkeypatch):
    seen, images = haryai_client
    monkeypatch.setenv("HARYAI_API_KEY", "test-key")

    image_gen.generate_image("a cat", model=None, provider="haryai", width=1536, height=1024)

    assert seen == {"api_key": "test-key", "base_url": "https://api.haryai.com/v1"}
    images.generate.assert_called_once_with(
        model="gpt-image-2.6-flare", prompt="a cat", n=1, size="1536x1024"
    )


def test_generate_image_haryai_without_key_does_not_use_openai_credentials(haryai_client, monkeypatch):
    seen, images = haryai_client
    monkeypatch.delenv("HARYAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")

    with pytest.raises(ValueError, match="HARYAI_API_KEY"):
        image_gen.generate_image("a cat", model="gpt-image-2.6-flare", provider="haryai")

    assert seen == {}
    images.generate.assert_not_called()

import os
import tempfile
import pytest
from npcpy.llm_funcs import get_llm_response, gen_image, execute_llm_command, check_llm_command, breathe, resolve_model_provider
from npcpy.npc_compiler import NPC


def test_get_llm_response_basic():
    """Test basic LLM response"""
    response = get_llm_response(
        prompt="What is 2+2? Answer only with the number.",
        model="llama3.2:latest",
        provider="ollama"
    )
    assert response is not None
    print(f"Response: {response}")


def test_get_llm_response_with_messages():
    """Test LLM response with conversation history"""
    messages = [
        {"role": "user", "content": "Hi there!"},
        {"role": "assistant", "content": "Hello! How can I help you?"},
    ]
    
    response = get_llm_response(
        prompt="What did I just say?",
        messages=messages,
        model="llama3.2:latest",
        provider="ollama"
    )
    assert response is not None
    print(f"Conversation response: {response}")


def test_get_llm_response_with_attachments():
    """Test LLM response with file attachments"""
    temp_dir = tempfile.mkdtemp()
    test_file = os.path.join(temp_dir, "test.txt")
    
    with open(test_file, "w") as f:
        f.write("This is a test document with important information.")
    
    try:
        response = get_llm_response(
            prompt="What does the attached file contain?",
            attachments=[test_file],
            model="llama3.2:latest", 
            provider="ollama"
        )
        assert response is not None
        print(f"Attachment response: {response}")
    finally:
        import shutil
        shutil.rmtree(temp_dir)


def test_execute_llm_command():
    """Test LLM command execution"""
    try:
        result = execute_llm_command(
            command="Tell me a very short joke",
            model="llama3.2:latest",
            provider="ollama"
        )
        assert result is not None
        print(f"Command result: {result}")
    except Exception as e:
        print(f"Command execution failed: {e}")


def test_check_llm_command():
    """Test LLM command checking"""
    try:
        result = check_llm_command(
            command="Calculate 5 * 7",
            model="llama3.2:latest",
            provider="ollama"
        )
        assert result is not None
        print(f"Command check result: {result}")
    except Exception as e:
        print(f"Command check failed: {e}")


def test_get_llm_response_transformers():
    result = get_llm_response(
        prompt="hello",
        model="Qwen/Qwen3-1.7b", 
        provider="transformers"
    )

    result = get_llm_response(
        prompt="what is 2+2",
        model="qwen3/qwen3-1.7b",
        provider="transformers",
        messages=[{"role": "user", "content": "hi"}]
    )

    result = get_llm_response(
        prompt="test",
        provider="transformers"
    )
def test_gen_image():
    """Test image generation"""
    try:

        result = gen_image(
            prompt="A really red circle that is redder than the reddest red redded in redding",
            model="dall-e-3",
            provider="openai"
        )
        if result:
            print(f"Generated image type: {type(result)}")
        else:
            print("Image generation returned None (expected without API key)")
    except Exception as e:
        print(f"Image generation failed (expected without API key): {e}")


def test_get_llm_response_with_npc():
    """Test LLM response using NPC"""
    try:
        test_npc = NPC(
            name="test_npc",
            primary_directive="You are a helpful test assistant",
            model="llama3.2:latest",
            provider="ollama"
        )
        
        response = get_llm_response(
            prompt="Hello, introduce yourself briefly.",
            npc=test_npc
        )
        assert response is not None
        print(f"NPC response: {response}")
    except Exception as e:
        print(f"NPC test failed: {e}")


def test_streaming_response():
    """Test streaming LLM response"""
    try:
        response = get_llm_response(
            prompt="Count from 1 to 3",
            model="llama3.2:latest",
            provider="ollama",
            stream=True
        )
        assert response is not None
        print(f"Streaming response: {response}")
    except Exception as e:
        print(f"Streaming failed: {e}")
        
def test_breathe():
    messages = [
    {'role': 'user', 'content': 'I need a function to add two numbers'},
    {'role': 'assistant', 'content': 'def add(a, b): return a + b'},
    {'role': 'user', 'content': 'Now make it work with strings too'}
    ]
    result = breathe(messages)
    print("Test 2 - Coding:")
    print(result)
    print()

    
    messages = [
        {'role': 'user', 'content': 'I want to build a todo app'},
        {'role': 'assistant', 'content': 'What features do you need?'},
        {'role': 'user', 'content': 'Add tasks, mark complete, delete'},
        {'role': 'assistant', 'content': 'Use Flask for backend and React for frontend?'},
        {'role': 'user', 'content': 'Just Flask for now, keep it simple'}
    ]
    result = breathe(messages)
    print("Test 3 - Project:")
    print(result)


class TestMiniMaxRouting:
    """Test MiniMax API URL / protocol normalization in llm_funcs."""

    def test_resolve_minimax_by_model_id(self, monkeypatch):
        """lookup_provider returns minimax for exact model IDs."""
        monkeypatch.delenv("MINIMAX_API_URL", raising=False)
        m, p, url, key = resolve_model_provider(model="MiniMax-M2.7")
        assert p == "openai"
        assert url == "https://api.minimax.io/v1"

    def test_resolve_minimax_api_key_from_env(self, monkeypatch):
        monkeypatch.delenv("MINIMAX_API_URL", raising=False)
        monkeypatch.setenv("MINIMAX_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="MiniMax-M3", provider="minimax")
        assert p == "openai"
        assert key == "test-key"

    @pytest.mark.parametrize(
        ("api_url", "expected_provider", "expected_url"),
        [
            (None, "openai", "https://api.minimax.io/v1"),
            ("https://api.minimaxi.com/v1", "openai", "https://api.minimaxi.com/v1"),
            ("https://api.minimax.io/anthropic", "anthropic", "https://api.minimax.io/anthropic"),
            ("https://api.minimaxi.com/anthropic", "anthropic", "https://api.minimaxi.com/anthropic"),
        ],
    )
    def test_resolve_minimax_protocol(self, monkeypatch, api_url, expected_provider, expected_url):
        monkeypatch.delenv("MINIMAX_API_URL", raising=False)
        m, p, url, key = resolve_model_provider(
            model="MiniMax-M2.7",
            provider="minimax",
            api_url=api_url,
            api_key="test-key",
        )
        assert p == expected_provider
        assert url == expected_url

    def test_get_llm_response_passes_minimax_routing(self, monkeypatch):
        """get_llm_response normalizes minimax to openai/anthropic before calling get_litellm_response."""
        import npcpy.llm_funcs as llm_funcs_module

        monkeypatch.delenv("MINIMAX_API_URL", raising=False)
        monkeypatch.setenv("MINIMAX_API_KEY", "test-key")

        captured = {}

        def fake_get_litellm_response(*args, **kwargs):
            captured.update(kwargs)
            return {"response": "ok", "messages": []}

        monkeypatch.setattr(llm_funcs_module, "get_litellm_response", fake_get_litellm_response)

        result = get_llm_response(
            "Hello",
            model="MiniMax-M2.7",
            provider="minimax",
            api_url="https://api.minimax.io/anthropic",
        )

        assert result["response"] == "ok"
        assert captured["provider"] == "anthropic"
        assert captured["api_url"] == "https://api.minimax.io/anthropic"
        assert captured["api_key"] == "test-key"
        assert captured["model"] == "MiniMax-M2.7"

    def test_minimax_request_paths(self):
        """LiteLLM should append each protocol's request path to the MiniMax Base URL."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.server.paths.append(self.path)
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path.endswith("/chat/completions"):
                    payload = {
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "MiniMax-M3",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    }
                else:
                    payload = {
                        "id": "msg_test",
                        "type": "message",
                        "role": "assistant",
                        "model": "MiniMax-M2.7",
                        "content": [{"type": "text", "text": "ok"}],
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
        server.paths = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host = f"http://127.0.0.1:{server.server_port}"

        try:
            openai_result = get_llm_response(
                "Hello",
                model="MiniMax-M3",
                provider="minimax",
                api_url=f"{host}/v1",
                api_key="test-key",
                timeout=5,
            )
            anthropic_result = get_llm_response(
                "Hello",
                model="MiniMax-M2.7",
                provider="minimax",
                api_url=f"{host}/anthropic",
                api_key="test-key",
                timeout=5,
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        assert openai_result["response"] == "ok"
        assert anthropic_result["response"] == "ok"
        assert server.paths == [
            "/v1/chat/completions",
            "/anthropic/v1/messages",
        ]



class TestAtlasCloudRouting:
    """Test Atlas Cloud provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("ATLASCLOUD_API_URL", raising=False)
        monkeypatch.setenv("ATLASCLOUD_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="deepseek-ai/deepseek-v4-flash", provider="atlascloud")
        assert (m, p) == ("deepseek-ai/deepseek-v4-flash", "atlascloud")
        assert url == "https://api.atlascloud.ai/v1"
        assert key == "test-key"

    def test_resolve_alias_and_env_url_override(self, monkeypatch):
        monkeypatch.setenv("ATLASCLOUD_API_URL", "https://example.test/v1")
        monkeypatch.setenv("ATLASCLOUD_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="zai-org/glm-5.2", provider="atlas")
        assert p == "atlas"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("ATLASCLOUD_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="zai-org/glm-5.2", provider="atlascloud",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    def test_request_uses_gateway_url_key_and_model_id(self, monkeypatch):
        """The request goes to <base>/chat/completions with the Atlas key and the unmodified lab-prefixed model ID."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.captured.append((self.path, self.headers.get("Authorization"), body.get("model")))
                payload = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
        server.captured = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("ATLASCLOUD_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("ATLASCLOUD_API_KEY", "atlas-test-key")
            result = get_llm_response(
                "Hello", model="deepseek-ai/deepseek-v4-flash", provider="atlascloud"
            )
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.captured == [
            ("/v1/chat/completions", "Bearer atlas-test-key", "deepseek-ai/deepseek-v4-flash")
        ]


class TestCheaperInferenceRouting:
    """Test Cheaper Inference provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("CHEAPER_INFERENCE_API_URL", raising=False)
        monkeypatch.setenv("CHEAPER_INFERENCE_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="gpt-5.4-mini", provider="cheaperinference")
        assert (m, p) == ("gpt-5.4-mini", "cheaperinference")
        assert url == "https://api.cheaperinference.com/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("CHEAPER_INFERENCE_API_URL", "https://example.test/v1")
        monkeypatch.setenv("CHEAPER_INFERENCE_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="glm-5.3", provider="cheaperinference")
        assert p == "cheaperinference"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("CHEAPER_INFERENCE_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="glm-5.3", provider="cheaperinference",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    def test_request_uses_gateway_url_key_and_model_id(self, monkeypatch):
        """The request goes to <base>/chat/completions with the Cheaper Inference key and the unmodified model ID."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.captured.append((self.path, self.headers.get("Authorization"), body.get("model")))
                payload = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
        server.captured = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("CHEAPER_INFERENCE_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("CHEAPER_INFERENCE_API_KEY", "ci-test-key")
            result = get_llm_response(
                "Hello", model="gpt-5.4-mini", provider="cheaperinference"
            )
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.captured == [
            ("/v1/chat/completions", "Bearer ci-test-key", "gpt-5.4-mini")
        ]


class TestOpperRouting:
    """Test Opper provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("OPPER_API_URL", raising=False)
        monkeypatch.setenv("OPPER_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="claude-sonnet-4-6", provider="opper")
        assert (m, p) == ("claude-sonnet-4-6", "opper")
        assert url == "https://api.opper.ai/v3/compat"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("OPPER_API_URL", "https://example.test/v3/compat")
        monkeypatch.setenv("OPPER_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="gpt-5.4-mini", provider="opper")
        assert p == "opper"
        assert url == "https://example.test/v3/compat"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("OPPER_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="gpt-5.4-mini", provider="opper",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["claude-sonnet-4-6", "anthropic/claude-sonnet-4-6"])
    def test_request_uses_gateway_url_key_and_model_id(self, monkeypatch, model):
        """The request goes to <base>/chat/completions with the Opper key and the unmodified pool or pinned model ID."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.captured.append((self.path, self.headers.get("Authorization"), body.get("model")))
                payload = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
        server.captured = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("OPPER_API_URL", f"http://127.0.0.1:{server.server_port}/v3/compat")
            monkeypatch.setenv("OPPER_API_KEY", "opper-test-key")
            result = get_llm_response("Hello", model=model, provider="opper")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.captured == [
            ("/v3/compat/chat/completions", "Bearer opper-test-key", model)
        ]


class TestRuncrateRouting:
    """Test Runcrate provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("RUNCRATE_API_URL", raising=False)
        monkeypatch.setenv("RUNCRATE_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="deepseek-ai/DeepSeek-V4.1-Flash", provider="runcrate")
        assert (m, p) == ("deepseek-ai/DeepSeek-V4.1-Flash", "runcrate")
        assert url == "https://api.runcrate.ai/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("RUNCRATE_API_URL", "https://example.test/v1")
        monkeypatch.setenv("RUNCRATE_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="openai/gpt-oss-120b", provider="runcrate")
        assert p == "runcrate"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("RUNCRATE_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="openai/gpt-oss-120b", provider="runcrate",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["deepseek-ai/DeepSeek-V4.1-Flash", "openai/gpt-oss-120b"])
    def test_request_uses_gateway_url_key_and_model_id(self, monkeypatch, model):
        """The request goes to <base>/chat/completions with the Runcrate key and the unmodified vendor/model ID."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.captured.append((self.path, self.headers.get("Authorization"), body.get("model")))
                payload = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
        server.captured = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("RUNCRATE_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("RUNCRATE_API_KEY", "rc-test-key")
            result = get_llm_response("Hello", model=model, provider="runcrate")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.captured == [
            ("/v1/chat/completions", "Bearer rc-test-key", model)
        ]


class TestCloudGPURouting:
    """Test CloudGPU provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("CLOUDGPU_API_URL", raising=False)
        monkeypatch.setenv("CLOUDGPU_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="deepseek-v4.1-flash", provider="cloudgpu")
        assert (m, p) == ("deepseek-v4.1-flash", "cloudgpu")
        assert url == "https://cloudgpu.app/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("CLOUDGPU_API_URL", "https://example.test/v1")
        monkeypatch.setenv("CLOUDGPU_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="kimi-k2.7-code", provider="cloudgpu")
        assert p == "cloudgpu"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("CLOUDGPU_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="kimi-k2.7-code", provider="cloudgpu",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["deepseek-v4.1-flash", "kimi-k2.7-code"])
    def test_request_uses_gateway_url_key_and_model_id(self, monkeypatch, model):
        """The request goes to <base>/chat/completions with the CloudGPU key and the unmodified model ID."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.captured.append((self.path, self.headers.get("Authorization"), body.get("model")))
                payload = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
        server.captured = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("CLOUDGPU_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("CLOUDGPU_API_KEY", "cg-test-key")
            result = get_llm_response("Hello", model=model, provider="cloudgpu")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.captured == [
            ("/v1/chat/completions", "Bearer cg-test-key", model)
        ]


class TestObscurifyRouting:
    """Test Obscurify.ai provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("OBSCURIFY_API_URL", raising=False)
        monkeypatch.setenv("OBSCURIFY_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="deepseek/deepseek-v4-flash", provider="obscurify")
        assert (m, p) == ("deepseek/deepseek-v4-flash", "obscurify")
        assert url == "https://obscurify.ai/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("OBSCURIFY_API_URL", "https://example.test/v1")
        monkeypatch.setenv("OBSCURIFY_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="z-ai/glm-5.3", provider="obscurify")
        assert p == "obscurify"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("OBSCURIFY_API_URL", "https://example.test/v1")
        monkeypatch.setenv("OBSCURIFY_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="z-ai/glm-5.3", provider="obscurify",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["deepseek/deepseek-v4-flash", "moonshotai/kimi-k2-0905"])
    def test_request_keeps_vendor_prefixed_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the vendor/model ID unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("OBSCURIFY_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("OBSCURIFY_API_KEY", "obs-test-key")
            result = get_llm_response("Hello", model=model, provider="obscurify")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer obs-test-key", model)]


class TestCheapaimodelRouting:
    """Test cheapaimodel provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("CHEAPAIMODEL_API_URL", raising=False)
        monkeypatch.setenv("CHEAPAIMODEL_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="deepseek-v4-1-flash", provider="cheapaimodel")
        assert (m, p) == ("deepseek-v4-1-flash", "cheapaimodel")
        assert url == "https://api.cheapaimodel.ai/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("CHEAPAIMODEL_API_URL", "https://example.test/v1")
        monkeypatch.setenv("CHEAPAIMODEL_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="glm-5.3", provider="cheapaimodel")
        assert p == "cheapaimodel"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("CHEAPAIMODEL_API_URL", "https://example.test/v1")
        monkeypatch.setenv("CHEAPAIMODEL_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="glm-5.3", provider="cheapaimodel",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["deepseek-v4-1-flash", "kimi-k3"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the model ID unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("CHEAPAIMODEL_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("CHEAPAIMODEL_API_KEY", "cam-test-key")
            result = get_llm_response("Hello", model=model, provider="cheapaimodel")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer cam-test-key", model)]


class TestUberLLMRouting:
    """Test MartLLM provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("UBERLLM_API_URL", raising=False)
        monkeypatch.setenv("UBERLLM_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="deepseek/deepseek-v4.1-flash", provider="uberllm")
        assert (m, p) == ("deepseek/deepseek-v4.1-flash", "uberllm")
        assert url == "https://api.martllm.com/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("UBERLLM_API_URL", "https://example.test/v1")
        monkeypatch.setenv("UBERLLM_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="openai/gpt-5.4-mini", provider="uberllm")
        assert p == "uberllm"
class TestStandardComputeRouting:
    """Test Standard Compute provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("STANDARDCOMPUTE_API_URL", raising=False)
        monkeypatch.setenv("STANDARDCOMPUTE_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="StandardCompute", provider="standardcompute")
        assert (m, p) == ("StandardCompute", "standardcompute")
        assert url == "https://api.stdcmpt.com/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("STANDARDCOMPUTE_API_URL", "https://example.test/v1")
        monkeypatch.setenv("STANDARDCOMPUTE_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="z-ai/glm-5.3", provider="standardcompute")
        assert p == "standardcompute"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("UBERLLM_API_URL", "https://example.test/v1")
        monkeypatch.setenv("UBERLLM_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="openai/gpt-5.4-mini", provider="uberllm",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["deepseek/deepseek-v4.1-flash", "openai/gpt-5.4-mini"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the vendor/model ID unchanged."""
    @pytest.mark.parametrize("model", ["StandardCompute", "deepseek/deepseek-v4.1-flash"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the model ID unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("STANDARDCOMPUTE_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("STANDARDCOMPUTE_API_KEY", "sc-test-key")
            result = get_llm_response("Hello", model=model, provider="standardcompute")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer sc-test-key", model)]


class TestRequestyRouting:
    """Test Requesty provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("REQUESTY_API_URL", raising=False)
        monkeypatch.setenv("REQUESTY_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="openai/gpt-4o-mini", provider="requesty")
        assert (m, p) == ("openai/gpt-4o-mini", "requesty")
        assert url == "https://router.requesty.ai/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("REQUESTY_API_URL", "https://router.eu.requesty.ai/v1")
        monkeypatch.setenv("REQUESTY_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="anthropic/claude-sonnet-5", provider="requesty")
        assert p == "requesty"
        assert url == "https://router.eu.requesty.ai/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("REQUESTY_API_URL", "https://example.test/v1")
        monkeypatch.setenv("REQUESTY_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="openai/gpt-4o-mini", provider="requesty",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["openai/gpt-4o-mini", "anthropic/claude-sonnet-5"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the vendor/model ID unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("REQUESTY_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("REQUESTY_API_KEY", "rq-test-key")
            result = get_llm_response("Hello", model=model, provider="requesty")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer rq-test-key", model)]


class TestTeamoRouterRouting:
    """Test TeamoRouter provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("TEAMOROUTER_API_URL", raising=False)
        monkeypatch.setenv("TEAMOROUTER_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="glm-5.3", provider="teamorouter")
        assert (m, p) == ("glm-5.3", "teamorouter")
        assert url == "https://api.teamorouter.com/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("TEAMOROUTER_API_URL", "https://example.test/v1")
        monkeypatch.setenv("TEAMOROUTER_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="claude-sonnet-5-5", provider="teamorouter")
        assert p == "teamorouter"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("TEAMOROUTER_API_URL", "https://example.test/v1")
        monkeypatch.setenv("TEAMOROUTER_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="glm-5.3", provider="teamorouter",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["glm-5.3", "claude-sonnet-5-5"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the model ID unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("TEAMOROUTER_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("TEAMOROUTER_API_KEY", "tr-test-key")
            result = get_llm_response("Hello", model=model, provider="teamorouter")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer tr-test-key", model)]

class TestAigrowRouting:
    """Test AIGROW provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("AIGROW_API_URL", raising=False)
        monkeypatch.setenv("AIGROW_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="claude-haiku-5.5", provider="aigrow")
        assert (m, p) == ("claude-haiku-5.5", "aigrow")
        assert url == "https://aigrow.gg/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("AIGROW_API_URL", "https://example.test/v1")
        monkeypatch.setenv("AIGROW_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="gpt-6.2-sol", provider="aigrow")
        assert p == "aigrow"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("AIGROW_API_URL", "https://example.test/v1")
        monkeypatch.setenv("AIGROW_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="claude-haiku-5.5", provider="aigrow",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["claude-haiku-5.5", "gpt-6.2-sol", "gemini-4-neon"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """Plain IDs such as claude-haiku-5.5 reach <base>/chat/completions unchanged, with the AIGROW key."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("AIGROW_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("AIGROW_API_KEY", "ag-test-key")
            result = get_llm_response("Hello", model=model, provider="aigrow")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer ag-test-key", model)]


class TestOnomeoRouting:
    """Test onomeo provider resolution and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("ONOMEO_API_URL", raising=False)
        monkeypatch.setenv("ONOMEO_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="deepseek-v4.1-flash", provider="onomeo")
        assert (m, p) == ("deepseek-v4.1-flash", "onomeo")
        assert url == "https://onomeo.com/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("ONOMEO_API_URL", "https://example.test/v1")
        monkeypatch.setenv("ONOMEO_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="claude-sonnet-5.5", provider="onomeo")
        assert p == "onomeo"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("ONOMEO_API_URL", "https://example.test/v1")
        monkeypatch.setenv("ONOMEO_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="deepseek-v4.1-flash", provider="onomeo",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["deepseek-v4.1-flash", "claude-sonnet-5.5", "gpt-6.1-sol"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """Plain IDs such as deepseek-v4.1-flash reach <base>/chat/completions unchanged, with the onomeo key."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("ONOMEO_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("ONOMEO_API_KEY", "on-test-key")
            result = get_llm_response("Hello", model=model, provider="onomeo")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer on-test-key", model)]


class TestTrustedRouterRouting:
    """Test TrustedRouter provider resolution, live model discovery, and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("TRUSTEDROUTER_API_URL", raising=False)
        monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="trustedrouter/zdr", provider="trustedrouter")
        assert (m, p) == ("trustedrouter/zdr", "trustedrouter")
        assert url == "https://api.trustedrouter.com/v1"
        assert key == "test-key"

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("TRUSTEDROUTER_API_URL", raising=False)
        monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(provider="trustedrouter")
        assert (m, p) == ("deepseek/deepseek-v4-flash", "trustedrouter")
        assert url == "https://api.trustedrouter.com/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("TRUSTEDROUTER_API_URL", "https://example.test/v1")
        monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="deepseek/deepseek-v4-flash", provider="trustedrouter")
        assert p == "trustedrouter"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("TRUSTEDROUTER_API_URL", "https://example.test/v1")
        monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="deepseek/deepseek-v4-flash", provider="trustedrouter",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["trustedrouter/zdr", "trustedrouter/e2e", "nyte/zdr"])
    def test_lookup_provider_presets(self, model):
        from npcpy.npc_sysenv import lookup_provider
        assert lookup_provider(model) == "trustedrouter"

    def test_missing_key_does_not_fall_back_to_openai_credentials(self, monkeypatch):
        from npcpy.gen import response as response_module
        monkeypatch.delenv("TRUSTEDROUTER_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="TRUSTEDROUTER_API_KEY"):
            get_llm_response("Hello", model="deepseek/deepseek-v4-flash", provider="trustedrouter")
        assert calls == []

    @pytest.mark.parametrize("model", [
        "deepseek/deepseek-v4-flash",
        "trustedrouter/zdr",
        "nyte/zdr",
        "openai/gpt-5.4-mini",
    ])
    def test_request_keeps_model_id_and_extra_body(self, monkeypatch, model):
        """Model IDs and extra_body fields such as min_privacy reach <base>/chat/completions unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((
                    self.path,
                    self.headers.get("Authorization"),
                    body.get("model"),
                    body.get("min_privacy"),
                ))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("TRUSTEDROUTER_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-test-key")
            result = get_llm_response(
                "Hello",
                model=model,
                provider="trustedrouter",
                extra_body={"min_privacy": 2},
            )
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer tr-test-key", model, 2)]

    def test_live_models_discovery_filters_internal_hidden_synthetic_and_non_chat(self, monkeypatch, tmp_path):
        """Live /v1/models discovery keeps public chat models and presets while dropping internal/hidden/synthetic/non-chat rows."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        from npcpy import npc_sysenv

        catalog = {
            "object": "list",
            "data": [
                {
                    "id": "trustedrouter/zdr",
                    "trustedrouter": {
                        "internal_only": False,
                        "configuration_hidden": False,
                        "synthetic_monitor": False,
                        "supports_chat": True,
                    },
                },
                {
                    "id": "deepseek/deepseek-v4-flash",
                    "trustedrouter": {
                        "internal_only": False,
                        "configuration_hidden": False,
                        "synthetic_monitor": False,
                        "supports_chat": True,
                    },
                },
                {
                    "id": "nyte/zdr",
                },
                {
                    "id": "trustedrouter/athena-1.0",
                    "trustedrouter": {"configuration_hidden": True, "supports_chat": True},
                },
                {
                    "id": "internal/canary",
                    "trustedrouter": {"internal_only": True, "supports_chat": True},
                },
                {
                    "id": "monitor/probe",
                    "trustedrouter": {"synthetic_monitor": True, "supports_chat": True},
                },
                {
                    "id": "openai/text-embedding-3-large",
                    "trustedrouter": {"supports_chat": False, "supports_embeddings": True},
                },
            ],
        }

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.server.seen.append((self.path, self.headers.get("Authorization")))
                data = json.dumps(catalog).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}/v1"
            monkeypatch.setenv("TRUSTEDROUTER_API_URL", base_url)
            monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-test-key")
            monkeypatch.setattr(npc_sysenv, "check_internet_connection", lambda timeout=5: True)

            discovered = npc_sysenv.fetch_trustedrouter_models()
            assert discovered == ["trustedrouter/zdr", "deepseek/deepseek-v4-flash", "nyte/zdr"]

            available = npc_sysenv.get_locally_available_models(str(tmp_path))
            assert available["trustedrouter/zdr"] == "trustedrouter"
            assert available["deepseek/deepseek-v4-flash"] == "trustedrouter"
            assert available["nyte/zdr"] == "trustedrouter"
            assert "trustedrouter/athena-1.0" not in available
            assert "internal/canary" not in available
            assert "monitor/probe" not in available
            assert "openai/text-embedding-3-large" not in available
        finally:
            server.shutdown()
            server.server_close()

        assert ("/v1/models", "Bearer tr-test-key") in server.seen

    def test_get_locally_available_models_fallback_on_error(self, monkeypatch, tmp_path):
        """Falls back to default TrustedRouter presets if /v1/models is unreachable."""
        from npcpy import npc_sysenv

        monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-test-key")
        monkeypatch.setattr(npc_sysenv, "check_internet_connection", lambda timeout=5: True)
        monkeypatch.setattr(
            npc_sysenv,
            "fetch_trustedrouter_models",
            lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
        )

        available = npc_sysenv.get_locally_available_models(str(tmp_path))
        assert available["deepseek/deepseek-v4-flash"] == "trustedrouter"
        assert available["trustedrouter/zdr"] == "trustedrouter"
        assert available["trustedrouter/e2e"] == "trustedrouter"
        assert available["trustedrouter/auto"] == "trustedrouter"

class TestLlmtrRouting:
    """Test LLMTR provider resolution, live model discovery, and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("LLMTR_API_URL", raising=False)
        monkeypatch.setenv("LLMTR_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="qwen/qwen3.8-flash", provider="llmtr")
        assert (m, p) == ("qwen/qwen3.8-flash", "llmtr")
        assert url == "https://llmtr.com/v1"
        assert key == "test-key"

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("LLMTR_API_URL", raising=False)
        monkeypatch.setenv("LLMTR_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(provider="llmtr")
        assert (m, p) == ("qwen/qwen3.8-flash", "llmtr")
        assert url == "https://llmtr.com/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("LLMTR_API_URL", "https://example.test/v1")
        monkeypatch.setenv("LLMTR_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="qwen/qwen3.8-flash", provider="llmtr")
        assert p == "llmtr"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("LLMTR_API_URL", "https://example.test/v1")
        monkeypatch.setenv("LLMTR_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="qwen/qwen3.8-flash", provider="llmtr",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    def test_missing_key_does_not_fall_back_to_openai_credentials(self, monkeypatch):
        from npcpy.gen import response as response_module
        monkeypatch.delenv("LLMTR_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="LLMTR_API_KEY"):
            get_llm_response("Hello", model="qwen/qwen3.8-flash", provider="llmtr")
        assert calls == []

    @pytest.mark.parametrize("model", [
        "qwen/qwen3.8-flash",
        "qwen/qwen3.8-max",
        "mistral/devstral-medium-latest",
        "qwen/qwen3.8-27b-free",
    ])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """vendor/model IDs reach <base>/chat/completions unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((
                    self.path,
                    self.headers.get("Authorization"),
                    body.get("model"),
                ))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("LLMTR_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("LLMTR_API_KEY", "llmtr-test-key")
            result = get_llm_response(
                "Hello",
                model=model,
                provider="llmtr",
            )
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer llmtr-test-key", model)]

    def test_live_models_discovery_keeps_catalog_ids_and_drops_invalid_rows(self, monkeypatch, tmp_path):
        """Live /v1/models discovery keeps vendor/model IDs and skips empty or non-object rows."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        from npcpy import npc_sysenv

        catalog = {
            "object": "list",
            "data": [
                {"id": "qwen/qwen3.8-flash"},
                {"id": "qwen/qwen3.8-max"},
                {"id": "mistral/devstral-medium-latest"},
                {"id": "qwen/qwen3.8-27b-free"},
                {"id": "qwen/qwen3.8-flash"},
                {"id": ""},
                {"id": 123},
                "not-an-object",
                {},
            ],
        }

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.server.seen.append((self.path, self.headers.get("Authorization")))
                data = json.dumps(catalog).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}/v1"
            monkeypatch.setenv("LLMTR_API_URL", base_url)
            monkeypatch.setenv("LLMTR_API_KEY", "llmtr-test-key")
            monkeypatch.setattr(npc_sysenv, "check_internet_connection", lambda timeout=5: True)

            discovered = npc_sysenv.fetch_llmtr_models()
            assert discovered == [
                "qwen/qwen3.8-flash",
                "qwen/qwen3.8-max",
                "mistral/devstral-medium-latest",
                "qwen/qwen3.8-27b-free",
            ]

            available = npc_sysenv.get_locally_available_models(str(tmp_path))
            assert available["qwen/qwen3.8-flash"] == "llmtr"
            assert available["qwen/qwen3.8-max"] == "llmtr"
            assert available["mistral/devstral-medium-latest"] == "llmtr"
            assert available["qwen/qwen3.8-27b-free"] == "llmtr"
        finally:
            server.shutdown()
            server.server_close()

        assert ("/v1/models", "Bearer llmtr-test-key") in server.seen

    def test_get_locally_available_models_fallback_on_error(self, monkeypatch, tmp_path):
        """Falls back to default LLMTR model IDs if /v1/models is unreachable."""
        from npcpy import npc_sysenv

        monkeypatch.setenv("LLMTR_API_KEY", "llmtr-test-key")
        monkeypatch.setattr(npc_sysenv, "check_internet_connection", lambda timeout=5: True)
        monkeypatch.setattr(
            npc_sysenv,
            "fetch_llmtr_models",
            lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
        )

        available = npc_sysenv.get_locally_available_models(str(tmp_path))
        assert available["qwen/qwen3.8-flash"] == "llmtr"
        assert available["qwen/qwen3.8-max"] == "llmtr"
        assert available["mistral/devstral-medium-latest"] == "llmtr"
        assert available["qwen/qwen3.8-27b-free"] == "llmtr"

class TestMorseRouting:
    """Test Morse provider resolution, live model discovery, and request routing."""

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("MORSE_API_URL", raising=False)
        monkeypatch.setenv("MORSE_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="deepseek/deepseek-v4.1-flash", provider="morse")
        assert (m, p) == ("deepseek/deepseek-v4.1-flash", "morse")
        assert url == "https://inference.trymorse.ai/v1"
        assert key == "test-key"

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("MORSE_API_URL", raising=False)
        monkeypatch.setenv("MORSE_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(provider="morse")
        assert (m, p) == ("deepseek/deepseek-v4.1-flash", "morse")
        assert url == "https://inference.trymorse.ai/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("MORSE_API_URL", "https://example.test/v1")
        monkeypatch.setenv("MORSE_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="deepseek/deepseek-v4.1-flash", provider="morse")
        assert p == "morse"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("MORSE_API_URL", "https://example.test/v1")
        monkeypatch.setenv("MORSE_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="deepseek/deepseek-v4.1-flash", provider="morse",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    def test_missing_key_does_not_fall_back_to_openai_credentials(self, monkeypatch):
        from npcpy.gen import response as response_module
        monkeypatch.delenv("MORSE_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="MORSE_API_KEY"):
            get_llm_response("Hello", model="deepseek/deepseek-v4.1-flash", provider="morse")
        assert calls == []

    @pytest.mark.parametrize("model", [
        "deepseek/deepseek-v4.1-flash",
        "z-ai/glm-5.3-uncensored",
        "moonshotai/kimi-k2.6",
        "qwen/qwen3-coder",
    ])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """vendor/model IDs reach <base>/chat/completions unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((
                    self.path,
                    self.headers.get("Authorization"),
                    body.get("model"),
                ))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("MORSE_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("MORSE_API_KEY", "morse-test-key")
            result = get_llm_response(
                "Hello",
                model=model,
                provider="morse",
            )
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer morse-test-key", model)]

    def test_live_models_discovery_keeps_catalog_ids_and_drops_invalid_rows(self, monkeypatch, tmp_path):
        """Live /v1/models discovery keeps vendor/model IDs and skips empty or non-object rows."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        from npcpy import npc_sysenv

        catalog = {
            "object": "list",
            "data": [
                {"id": "deepseek/deepseek-v4.1-flash"},
                {"id": "z-ai/glm-5.3-uncensored"},
                {"id": "moonshotai/kimi-k2.6"},
                {"id": "qwen/qwen3-coder"},
                {"id": "deepseek/deepseek-v4.1-flash"},
                {"id": ""},
                {"id": 123},
                "not-an-object",
                {},
            ],
        }

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.server.seen.append((self.path, self.headers.get("Authorization")))
                data = json.dumps(catalog).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}/v1"
            monkeypatch.setenv("MORSE_API_URL", base_url)
            monkeypatch.setenv("MORSE_API_KEY", "morse-test-key")
            monkeypatch.setattr(npc_sysenv, "check_internet_connection", lambda timeout=5: True)

            discovered = npc_sysenv.fetch_morse_models()
            assert discovered == [
                "deepseek/deepseek-v4.1-flash",
                "z-ai/glm-5.3-uncensored",
                "moonshotai/kimi-k2.6",
                "qwen/qwen3-coder",
            ]

            available = npc_sysenv.get_locally_available_models(str(tmp_path))
            assert available["deepseek/deepseek-v4.1-flash"] == "morse"
            assert available["z-ai/glm-5.3-uncensored"] == "morse"
            assert available["moonshotai/kimi-k2.6"] == "morse"
            assert available["qwen/qwen3-coder"] == "morse"
        finally:
            server.shutdown()
            server.server_close()

        assert ("/v1/models", "Bearer morse-test-key") in server.seen

    def test_get_locally_available_models_fallback_on_error(self, monkeypatch, tmp_path):
        """Falls back to default Morse model IDs if /v1/models is unreachable."""
        from npcpy import npc_sysenv

        monkeypatch.setenv("MORSE_API_KEY", "morse-test-key")
        monkeypatch.setattr(npc_sysenv, "check_internet_connection", lambda timeout=5: True)
        monkeypatch.setattr(
            npc_sysenv,
            "fetch_morse_models",
            lambda **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
        )

        available = npc_sysenv.get_locally_available_models(str(tmp_path))
        assert available["deepseek/deepseek-v4.1-flash"] == "morse"
        assert available["z-ai/glm-5.3-uncensored"] == "morse"
        assert available["moonshotai/kimi-k2.6"] == "morse"
        assert available["qwen/qwen3-coder"] == "morse"


class TestWorldRouterRouting:
    """Test WorldRouter provider resolution and request routing."""

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("WORLDROUTER_API_URL", raising=False)
        monkeypatch.setenv("WORLDROUTER_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(provider="worldrouter")
        assert (m, p) == ("claude-opus-5-5:value-lite", "worldrouter")
        assert url == "https://inference-api.worldrouter.ai/v1"
        assert key == "test-key"

    def test_missing_key_does_not_fall_back_to_openai_credentials(self, monkeypatch):
        from npcpy.gen import response as response_module
        monkeypatch.delenv("WORLDROUTER_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="WORLDROUTER_API_KEY"):
            get_llm_response("Hello", model="claude-opus-5-5:value-lite", provider="worldrouter")
        assert calls == []

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("WORLDROUTER_API_URL", raising=False)
        monkeypatch.setenv("WORLDROUTER_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="claude-opus-5-5:value-lite", provider="worldrouter")
        assert (m, p) == ("claude-opus-5-5:value-lite", "worldrouter")
        assert url == "https://inference-api.worldrouter.ai/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("WORLDROUTER_API_URL", "https://example.test/v1")
        monkeypatch.setenv("WORLDROUTER_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="claude-opus-5-5:value-lite", provider="worldrouter")
        assert p == "worldrouter"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("WORLDROUTER_API_URL", "https://example.test/v1")
        monkeypatch.setenv("WORLDROUTER_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="claude-opus-5-5:value-lite", provider="worldrouter",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["claude-opus-5-5:value-lite", "deepseek-v4-flash"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the model ID unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("WORLDROUTER_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("WORLDROUTER_API_KEY", "wr-test-key")
            result = get_llm_response("Hello", model=model, provider="worldrouter")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer wr-test-key", model)]


class TestAtlaraRouting:
    """Test Atlara provider resolution and request routing."""

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("ATLARA_API_URL", raising=False)
        monkeypatch.setenv("ATLARA_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(provider="atlara")
        assert (m, p) == ("DeepSeek-V4.1-Flash", "atlara")
        assert url == "https://api.atlara.ai/v1"
        assert key == "test-key"

    def test_missing_key_does_not_fall_back_to_openai_credentials(self, monkeypatch):
        from npcpy.gen import response as response_module
        monkeypatch.delenv("ATLARA_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="ATLARA_API_KEY"):
            get_llm_response("Hello", model="DeepSeek-V4.1-Flash", provider="atlara")
        assert calls == []

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("ATLARA_API_URL", raising=False)
        monkeypatch.setenv("ATLARA_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="DeepSeek-V4.1-Flash", provider="atlara")
        assert (m, p) == ("DeepSeek-V4.1-Flash", "atlara")
        assert url == "https://api.atlara.ai/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("ATLARA_API_URL", "https://example.test/v1")
        monkeypatch.setenv("ATLARA_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="DeepSeek-V4.1-Flash", provider="atlara")
        assert p == "atlara"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("ATLARA_API_URL", "https://example.test/v1")
        monkeypatch.setenv("ATLARA_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="DeepSeek-V4.1-Flash", provider="atlara",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["DeepSeek-V4.1-Flash", "sonnet-5.5", "deepseek/deepseek-v4-flash"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the model ID unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("ATLARA_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("ATLARA_API_KEY", "atlara-test-key")
            result = get_llm_response("Hello", model=model, provider="atlara")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer atlara-test-key", model)]


class TestImpactRelayRouting:
    """Test Impact Relay provider resolution and request routing."""

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("IMPACTRELAY_API_URL", raising=False)
        monkeypatch.setenv("IMPACTRELAY_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(provider="impactrelay")
        assert (m, p) == ("gpt-6.1-sol", "impactrelay")
        assert url == "https://api.impact-relay.com/v1"
        assert key == "test-key"

    def test_missing_key_does_not_fall_back_to_openai_credentials(self, monkeypatch):
        from npcpy.gen import response as response_module
        monkeypatch.delenv("IMPACTRELAY_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="IMPACTRELAY_API_KEY"):
            get_llm_response("Hello", model="gpt-6.1-sol", provider="impactrelay")
        assert calls == []

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("IMPACTRELAY_API_URL", raising=False)
        monkeypatch.setenv("IMPACTRELAY_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="gpt-6.1-sol", provider="impactrelay")
        assert (m, p) == ("gpt-6.1-sol", "impactrelay")
        assert url == "https://api.impact-relay.com/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("IMPACTRELAY_API_URL", "https://example.test/v1")
        monkeypatch.setenv("IMPACTRELAY_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="gpt-6.1-sol", provider="impactrelay")
        assert p == "impactrelay"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("IMPACTRELAY_API_URL", "https://example.test/v1")
        monkeypatch.setenv("IMPACTRELAY_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="gpt-6.1-sol", provider="impactrelay",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["gpt-6.1-sol", "claude-sonnet-5-5"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the model ID unchanged."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("IMPACTRELAY_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("IMPACTRELAY_API_KEY", "ir-test-key")
            result = get_llm_response("Hello", model=model, provider="impactrelay")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer ir-test-key", model)]


class TestStraitlyRouting:
    """Test Straitly provider resolution and request routing."""

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("STRAITLY_API_URL", raising=False)
        monkeypatch.setenv("STRAITLY_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(provider="straitly")
        assert (m, p) == ("deepseek/deepseek-v4-1-flash-1017", "straitly")
        assert url == "https://api.straitly.ai/v1"
class TestInferRouting:
    """Test Infer provider resolution and request routing."""

    def test_resolve_default_model_when_omitted(self, monkeypatch):
        monkeypatch.delenv("INFER_API_URL", raising=False)
        monkeypatch.setenv("INFER_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(provider="infer")
        assert (m, p) == ("infer/gpt-6.2-sol:low-cost", "infer")
        assert url == "https://infer.flow7.org/v1"
        assert key == "test-key"

    def test_missing_key_does_not_fall_back_to_openai_credentials(self, monkeypatch):
        from npcpy.gen import response as response_module
        monkeypatch.delenv("STRAITLY_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="STRAITLY_API_KEY"):
            get_llm_response("Hello", model="deepseek/deepseek-v4-1-flash-1017", provider="straitly")
        assert calls == []

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("STRAITLY_API_URL", raising=False)
        monkeypatch.setenv("STRAITLY_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="deepseek/deepseek-v4-1-flash-1017", provider="straitly")
        assert (m, p) == ("deepseek/deepseek-v4-1-flash-1017", "straitly")
        assert url == "https://api.straitly.ai/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("STRAITLY_API_URL", "https://example.test/v1")
        monkeypatch.setenv("STRAITLY_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="deepseek/deepseek-v4-1-flash-1017", provider="straitly")
        assert p == "straitly"
        monkeypatch.delenv("INFER_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="INFER_API_KEY"):
            get_llm_response("Hello", model="infer/gpt-6.2-sol:low-cost", provider="infer")
        assert calls == []

    @pytest.mark.parametrize("env_key, arg_key", [("", None), (None, "")])
    def test_blank_key_does_not_fall_back_to_openai_credentials(self, monkeypatch, env_key, arg_key):
        from npcpy.gen import response as response_module
        if env_key is None:
            monkeypatch.delenv("INFER_API_KEY", raising=False)
        else:
            monkeypatch.setenv("INFER_API_KEY", env_key)
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
        calls = []
        monkeypatch.setattr(response_module, "completion", lambda **kwargs: calls.append(kwargs))
        with pytest.raises(ValueError, match="INFER_API_KEY"):
            get_llm_response("Hello", model="infer/gpt-6.2-sol:low-cost", provider="infer", api_key=arg_key)
        assert calls == []

    def test_resolve_defaults(self, monkeypatch):
        monkeypatch.delenv("INFER_API_URL", raising=False)
        monkeypatch.setenv("INFER_API_KEY", "test-key")
        m, p, url, key = resolve_model_provider(model="infer/gpt-6.2-sol:low-cost", provider="infer")
        assert (m, p) == ("infer/gpt-6.2-sol:low-cost", "infer")
        assert url == "https://infer.flow7.org/v1"
        assert key == "test-key"

    def test_resolve_env_url_override(self, monkeypatch):
        monkeypatch.setenv("INFER_API_URL", "https://example.test/v1")
        monkeypatch.setenv("INFER_API_KEY", "env-key")
        _, p, url, key = resolve_model_provider(model="infer/gpt-6.2-sol:low-cost", provider="infer")
        assert p == "infer"
        assert url == "https://example.test/v1"
        assert key == "env-key"

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setenv("STRAITLY_API_URL", "https://example.test/v1")
        monkeypatch.setenv("STRAITLY_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="deepseek/deepseek-v4-1-flash-1017", provider="straitly",
        )
        monkeypatch.setenv("INFER_API_URL", "https://example.test/v1")
        monkeypatch.setenv("INFER_API_KEY", "env-key")
        _, _, url, key = resolve_model_provider(
            model="infer/gpt-6.2-sol:low-cost", provider="infer",
            api_url="https://other.test/v1", api_key="arg-key",
        )
        assert url == "https://other.test/v1"
        assert key == "arg-key"

    @pytest.mark.parametrize("model", ["deepseek/deepseek-v4-1-flash-1017", "claude-sonnet-5-5", "gpt-6.1-sol"])
    def test_request_keeps_model_id(self, monkeypatch, model):
        """The request hits <base>/chat/completions with the key and the model ID unchanged."""
    @pytest.mark.parametrize("entry, model, expected", [
        ("llm", "infer/gpt-6.2-sol:low-cost", "infer/gpt-6.2-sol:low-cost"),
        ("llm", "infer/claude-opus-5-5:low-cost", "infer/claude-opus-5-5:low-cost"),
        ("litellm", None, "infer/gpt-6.2-sol:low-cost"),
    ])
    def test_request_keeps_model_id(self, monkeypatch, entry, model, expected):
        """The request hits <base>/chat/completions with the key and the model ID unchanged.

        An omitted model gets the Infer default through both entry points.
        """
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.server.seen.append((self.path, self.headers.get("Authorization"), body.get("model")))
                data = json.dumps({
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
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
        server.seen = []
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            monkeypatch.setenv("STRAITLY_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("STRAITLY_API_KEY", "st-test-key")
            result = get_llm_response("Hello", model=model, provider="straitly")
            monkeypatch.setenv("INFER_API_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("INFER_API_KEY", "infer-test-key")
            if entry == "llm":
                result = get_llm_response("Hello", model=model, provider="infer")
            else:
                from npcpy.gen.response import get_litellm_response
                result = get_litellm_response("Hello", model=model, provider="infer")
        finally:
            server.shutdown()
            server.server_close()

        assert result["response"] == "ok"
        assert server.seen == [("/v1/chat/completions", "Bearer st-test-key", model)]
        assert server.seen == [("/v1/chat/completions", "Bearer infer-test-key", expected)]

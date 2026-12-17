import base64
import io
from unittest.mock import MagicMock, patch

from PIL import Image

from npcpy.gen.image_gen import ollama_image_gen


def _mock_ok_response():
    img = Image.new("RGB", (2, 2), color="red")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    resp = MagicMock()
    resp.ok = True
    resp.json.return_value = {"image": b64}
    return resp


def test_ollama_image_gen_uses_ollama_host_env(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_URL", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://10.0.0.5:11434")

    with patch("requests.post", return_value=_mock_ok_response()) as mock_post:
        images = ollama_image_gen("a red square")

    assert len(images) == 1
    assert mock_post.call_args.args[0] == "http://10.0.0.5:11434/api/generate"


def test_ollama_image_gen_normalizes_bare_ollama_host(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_URL", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")

    with patch("requests.post", return_value=_mock_ok_response()) as mock_post:
        ollama_image_gen("a red square")

    assert mock_post.call_args.args[0] == "http://127.0.0.1:11434/api/generate"


def test_ollama_image_gen_strips_trailing_slash(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_URL", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "https://ollama.example.com/")

    with patch("requests.post", return_value=_mock_ok_response()) as mock_post:
        ollama_image_gen("a red square")

    assert mock_post.call_args.args[0] == "https://ollama.example.com/api/generate"


def test_ollama_image_gen_normalizes_explicit_api_url(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_URL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    with patch("requests.post", return_value=_mock_ok_response()) as mock_post:
        ollama_image_gen("a red square", api_url="ollama.internal:11434/")

    assert mock_post.call_args.args[0] == "http://ollama.internal:11434/api/generate"


def test_ollama_image_gen_prefers_ollama_api_url_over_host(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_URL", "http://api-url.local:11434/")
    monkeypatch.setenv("OLLAMA_HOST", "http://host.local:11434")

    with patch("requests.post", return_value=_mock_ok_response()) as mock_post:
        ollama_image_gen("a red square")

    assert mock_post.call_args.args[0] == "http://api-url.local:11434/api/generate"


def test_ollama_image_gen_default_localhost(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_URL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    with patch("requests.post", return_value=_mock_ok_response()) as mock_post:
        ollama_image_gen("a red square")

    assert mock_post.call_args.args[0] == "http://localhost:11434/api/generate"

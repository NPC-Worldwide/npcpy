import base64
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from npcpy.gen import embeddings as embeddings_mod


@pytest.fixture
def fake_client(monkeypatch):
    """Install a fake ollama.Client and record every request it is asked to make."""
    requests = []

    def make_client(host=None):
        client = MagicMock()
        client._created_with_host = host

        def _request(cls, method, path, json=None, **kw):
            requests.append((method, path, json))
            n = len(json["input"]) if isinstance(json["input"], list) else 1
            return {"embeddings": [[0.5]] * n}

        client._request.side_effect = _request
        client.embed.side_effect = lambda model, input, **kw: SimpleNamespace(
            embeddings=[[0.5]] * (len(input) if isinstance(input, list) else 1)
        )
        return client

    fake_ollama = SimpleNamespace(Client=make_client)
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)
    return fake_ollama, requests


def test_text_inputs_use_embed_and_return_embeddings_key(fake_client):
    fake_ollama, _ = fake_client
    out = embeddings_mod.get_ollama_embeddings(["hello"], model="nomic-embed-text")
    assert out == [[0.5]]


def test_image_path_is_sent_as_base64_dict_to_ollama(tmp_path, fake_client):
    fake_ollama, requests = fake_client
    img = tmp_path / "x.png"
    raw = b"\x89PNG\r\n\x1a\nfake-bytes"
    img.write_bytes(raw)

    embeddings_mod.get_ollama_embeddings([str(img)], model="qwen3-vl-embedding")

    assert len(requests) == 1
    method, path, payload = requests[0]
    assert (method, path) == ("POST", "/api/embed")
    assert payload["model"] == "qwen3-vl-embedding"
    assert payload["input"] == [
        {"image": base64.b64encode(raw).decode("ascii")}
    ], "image must go to Ollama as a base64 blob, not to an HF model"


def test_mixed_text_and_image_preserve_order_and_shape(tmp_path, fake_client):
    fake_ollama, requests = fake_client
    img = tmp_path / "y.jpg"
    img.write_bytes(b"jpgbytes")
    out = embeddings_mod.get_ollama_embeddings(
        ["a text", str(img)], model="qwen3-vl-embedding"
    )
    payload = requests[0][2]["input"]
    assert payload[0] == "a text"
    assert payload[1] == {"image": base64.b64encode(b"jpgbytes").decode("ascii")}
    assert out == [[0.5], [0.5]]


def test_image_like_string_that_is_not_a_file_stays_text(fake_client):
    fake_ollama, requests = fake_client
    embeddings_mod.get_ollama_embeddings(["photo.png"])
    assert requests == [], "pure-text path uses client.embed, not raw _request"

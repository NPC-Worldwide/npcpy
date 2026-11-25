import sys
from unittest.mock import MagicMock

import pytest

from npcpy.gen import embeddings as embeddings_mod
from npcpy.gen.embeddings import get_ollama_embeddings


@pytest.fixture
def fake_ollama(monkeypatch):
    fake = MagicMock()
    fake.embeddings.return_value = {"embedding": [0.1, 0.2]}
    fake.embed.return_value = {"embeddings": [[0.1]]}
    monkeypatch.setitem(sys.modules, "ollama", fake)
    return fake


def test_image_path_raises_instead_of_embedding_path_text(tmp_path, fake_ollama):
    image = tmp_path / "x.png"
    image.write_bytes(b"not read")

    with pytest.raises(ValueError, match="nomic-embed-text"):
        get_ollama_embeddings([str(image)])

    fake_ollama.embed.assert_not_called()
    fake_ollama.embeddings.assert_not_called()


def test_image_path_routes_to_hf_when_image_model_given(tmp_path, monkeypatch, fake_ollama):
    image = tmp_path / "x.png"
    image.write_bytes(b"not read")
    calls = []

    def fake_hf(paths, model_name="nomic-ai/nomic-embed-vision-v1.5", device="cpu"):
        calls.append((list(paths), model_name))
        return [[9.0, 9.0] for _ in paths]

    monkeypatch.setattr(embeddings_mod, "get_hf_image_embeddings", fake_hf)

    out = get_ollama_embeddings([str(image)], image_model="nomic-ai/nomic-embed-vision-v1.5")

    assert out == [[9.0, 9.0]]
    assert calls == [([str(image)], "nomic-ai/nomic-embed-vision-v1.5")]
    fake_ollama.embeddings.assert_not_called()


def test_mixed_inputs_keep_order_and_route_images(tmp_path, monkeypatch, fake_ollama):
    image = tmp_path / "x.png"
    image.write_bytes(b"not read")
    monkeypatch.setattr(
        embeddings_mod, "get_hf_image_embeddings",
        lambda paths, model_name=None, device="cpu": [[-1.0] for _ in paths],
    )

    out = get_ollama_embeddings(["hello", str(image)], image_model="vision-model")

    assert out == [[0.1, 0.2], [-1.0]]
    fake_ollama.embeddings.assert_called_once_with(model="nomic-embed-text", prompt="hello")


def test_text_inputs_are_still_embedded(fake_ollama):
    assert get_ollama_embeddings(["hello"]) == [[0.1, 0.2]]


def test_image_like_string_that_is_not_a_file_is_text(fake_ollama):
    # A prompt that merely *looks* like a path must still be embedded as text.
    assert get_ollama_embeddings(["photo.png"]) == [[0.1, 0.2]]

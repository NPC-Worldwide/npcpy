import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from npcpy.gen import embeddings as embeddings_mod

MODEL = "nomic-ai/nomic-embed-vision-v1.5"


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "img.png"
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(path)
    return str(path)


@pytest.fixture
def fake_torch(monkeypatch):
    """Minimal torch stand-in so the ONNX path runs without torch installed."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        torch_mod = ModuleType("torch")
        torch_mod.nn = SimpleNamespace(Module=type("Module", (), {}))
        monkeypatch.setitem(sys.modules, "torch", torch_mod)
    return torch_mod


def test_onnx_nomic_vision_uses_cls_token(monkeypatch, image_path, fake_torch):
    # last_hidden_state with shape (batch, tokens, dim): the CLS token differs
    # from the mean over tokens, so the pooling choice is observable.
    hidden = np.array([[[3.0, 4.0], [0.0, -10.0], [0.0, -10.0]]], dtype="float32")

    class FakeProcessor:
        def __call__(self, images, return_tensors):
            return {"pixel_values": np.zeros((1, 3, 4, 4), dtype="float64")}

    class FakeSession:
        def run(self, output_names, feeds):
            assert feeds["pixel_values"].dtype == np.float32
            return [hidden]

    cache_key = f"_hf_image_embedder_{MODEL}_cpu"
    monkeypatch.setitem(
        embeddings_mod.__dict__, cache_key, (FakeProcessor(), FakeSession())
    )

    [vec] = embeddings_mod.get_hf_image_embeddings([image_path], model_name=MODEL)

    assert vec == pytest.approx([0.6, 0.8])

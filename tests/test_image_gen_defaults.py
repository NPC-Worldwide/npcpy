import base64
import io
import sys
import types
from unittest.mock import Mock

import pytest
from PIL import Image

from npcpy.gen import image_gen

# gpt-image-1 shut down on 2026-10-23 and dall-e-2/3 on 2026-05-12.
RETIRED = {"gpt-image-1", "dall-e-2", "dall-e-3"}


@pytest.fixture
def sent_models(monkeypatch):
    sent = []
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    def respond(**kwargs):
        sent.append(kwargs["model"])
        item = types.SimpleNamespace(b64_json=b64, url=None)
        return types.SimpleNamespace(data=[item])

    class FakeOpenAI:
        def __init__(self, *args, **kwargs):
            self.images = types.SimpleNamespace(edit=respond, generate=respond)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    return sent


def test_generate_image_openai_default_model_is_not_retired(sent_models):
    image_gen.generate_image("a cat", model=None, provider="openai")
    assert sent_models and sent_models[0] not in RETIRED


def test_generate_image_openai_with_empty_attachments(monkeypatch):
    images = Mock()
    images.generate.return_value = types.SimpleNamespace(data=[])
    client = types.SimpleNamespace(images=images)
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda: client))

    image_gen.generate_image(
        "a cat", model="gpt-image-2.5-sunburst", provider="openai", attachments=[]
    )

    images.generate.assert_called_once_with(
        model="gpt-image-2.5-sunburst", prompt="a cat", n=1, size="auto"
    )
    images.edit.assert_not_called()


@pytest.fixture
def openai_images(monkeypatch):
    images = Mock()
    images.generate.return_value = types.SimpleNamespace(data=[])
    client = types.SimpleNamespace(images=images)
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda: client))
    return images


def test_gen_image_openai_without_dims_sends_auto_size(openai_images):
    from npcpy.llm_funcs import gen_image

    gen_image("a cat", model="gpt-image-2.5-sunburst", provider="openai")

    assert openai_images.generate.call_args.kwargs["size"] == "auto"


def test_generate_image_openai_keeps_explicit_dims(openai_images):
    image_gen.generate_image(
        "a cat", model="gpt-image-2.5-sunburst", provider="openai", height=1536, width=1024
    )

    assert openai_images.generate.call_args.kwargs["size"] == "1024x1536"


def test_generate_image_diffusers_without_dims_keeps_1024(monkeypatch):
    calls = []

    def fake_diffusers(**kwargs):
        calls.append(kwargs)
        return Image.new("RGB", (4, 4))

    monkeypatch.setattr(image_gen, "generate_image_diffusers", fake_diffusers)
    image_gen.generate_image("a cat", model="sd", provider="diffusers")

    assert (calls[0]["height"], calls[0]["width"]) == (1024, 1024)


def test_generate_image_ollama_without_dims_keeps_1024(monkeypatch):
    calls = []

    def fake_ollama(**kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(image_gen, "ollama_image_gen", fake_ollama)
    image_gen.generate_image("a cat", model="x/z-image-turbo", provider="ollama")

    assert (calls[0]["height"], calls[0]["width"]) == (1024, 1024)


@pytest.mark.parametrize(
    "provider, backend",
    [("diffusers", "generate_image_diffusers"), ("ollama", "ollama_image_gen")],
)
def test_generate_image_rejects_attachments_it_cannot_send(monkeypatch, provider, backend):
    fake = Mock(return_value=[])
    monkeypatch.setattr(image_gen, backend, fake)

    with pytest.raises(ValueError, match=f"not supported with {provider} provider"):
        image_gen.generate_image(
            "make it blue", model="m", provider=provider, attachments=["in.png"]
        )

    fake.assert_not_called()


def test_edit_image_openai_default_model_is_not_retired(sent_models, tmp_path):
    path = tmp_path / "in.png"
    Image.new("RGB", (4, 4)).save(path)
    image_gen.edit_image("make it blue", str(path), provider="openai")
    assert sent_models and sent_models[0] not in RETIRED


def test_openai_image_gen_default_model_is_not_retired(sent_models):
    image_gen.openai_image_gen("a cat")
    assert sent_models and sent_models[0] not in RETIRED


@pytest.fixture
def sent_edits(monkeypatch):
    sent = []
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    def edit(**kwargs):
        image = kwargs["image"]
        handles = list(image) if isinstance(image, (list, tuple)) else [image]
        blobs = []
        for handle in handles:
            handle.seek(0)
            blobs.append(handle.read())
        sent.append(blobs)
        item = types.SimpleNamespace(b64_json=b64, url=None)
        return types.SimpleNamespace(data=[item])

    class FakeOpenAI:
        def __init__(self, *args, **kwargs):
            self.images = types.SimpleNamespace(edit=edit, generate=edit)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    return sent


def test_openai_image_gen_edit_sends_every_reference(sent_edits, tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    Image.new("RGB", (4, 4), "red").save(first)
    Image.new("RGB", (4, 4), "blue").save(second)
    image_gen.openai_image_gen(
        "combine both",
        attachments=[str(first), str(second)],
    )
    assert sent_edits == [[first.read_bytes(), second.read_bytes()]]


@pytest.mark.parametrize("attachments", [None, [], [b"ref"]])
def test_gemini_flash_image_honors_n_images(monkeypatch, attachments):
    genai = pytest.importorskip("google.genai")
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="PNG")
    part = types.SimpleNamespace(inline_data=types.SimpleNamespace(data=buf.getvalue()))
    candidate = types.SimpleNamespace(content=types.SimpleNamespace(parts=[part]))
    client = Mock()
    client.models.generate_content.return_value = types.SimpleNamespace(candidates=[candidate])
    monkeypatch.setattr(genai, "Client", lambda **kwargs: client)

    images = image_gen.generate_image(
        "a cat",
        model="gemini-3.1-flash-image",
        provider="gemini",
        n_images=3,
        attachments=attachments,
    )

    assert len(images) == 3
    assert client.models.generate_content.call_count == 3


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="PNG")
    return buf.getvalue()


def _install_fake_gemini(monkeypatch, models):
    """Stub google.genai so the Imagen routing test does not need the SDK."""
    genai_mod = types.ModuleType("google.genai")
    types_mod = types.ModuleType("google.genai.types")
    google_mod = types.ModuleType("google")

    class _Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    types_mod.GenerateContentConfig = _Config
    types_mod.GenerateImagesConfig = _Config
    types_mod.Part = types.SimpleNamespace(from_bytes=lambda **kwargs: kwargs)
    genai_mod.types = types_mod
    genai_mod.Client = lambda **kwargs: types.SimpleNamespace(models=models)
    google_mod.genai = genai_mod
    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)


@pytest.mark.parametrize("attachments", [None, []])
def test_generate_image_litellm_without_images_generates(monkeypatch, attachments):
    calls = []
    b64 = base64.b64encode(_png_bytes()).decode()

    def fake_image_generation(**kwargs):
        calls.append(kwargs)
        item = types.SimpleNamespace(b64_json=b64, url=None)
        return types.SimpleNamespace(data=[item])

    monkeypatch.setattr(image_gen, "image_generation", fake_image_generation)
    images = image_gen.generate_image(
        "a cat",
        model="flux",
        provider="together",
        attachments=attachments,
    )

    assert len(images) == 1
    assert calls == [{
        "prompt": "a cat",
        "model": "together/flux",
        "n": 1,
        "size": "1024x1024",
        "api_key": None,
        "api_base": None,
    }]


def test_generate_image_litellm_still_rejects_editing():
    with pytest.raises(ValueError, match="Image editing not supported"):
        image_gen.generate_image(
            "a cat",
            model="flux",
            provider="together",
            attachments=["ref.png"],
        )


@pytest.mark.parametrize("attachments", [None, []])
def test_gemini_imagen_without_images_uses_generate_images(monkeypatch, attachments):
    png = _png_bytes()
    calls = {"content": 0, "images": 0}

    class Models:
        def generate_content(self, **kwargs):
            calls["content"] += 1
            return types.SimpleNamespace(candidates=[])

        def generate_images(self, **kwargs):
            calls["images"] += 1
            generated = types.SimpleNamespace(image=types.SimpleNamespace(image_bytes=png))
            return types.SimpleNamespace(generated_images=[generated])

    _install_fake_gemini(monkeypatch, Models())
    images = image_gen.generate_image(
        "a cat",
        model="imagen-3.0-generate-002",
        provider="gemini",
        attachments=attachments,
        api_key="test-key",
    )

    assert calls == {"content": 0, "images": 1}
    assert len(images) == 1

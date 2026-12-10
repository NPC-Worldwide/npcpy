import base64
import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from npcpy.llm_funcs import gen_image


def test_gen_image_uses_npc_ollama_api_url(monkeypatch):
    npc = SimpleNamespace(
        provider="ollama",
        model="x/z-image-turbo",
        api_url="https://ollama.example.test",
    )
    png = BytesIO()
    Image.new("RGB", (4, 4)).save(png, format="PNG")
    response = Mock(ok=True)
    response.json.return_value = {"image": base64.b64encode(png.getvalue()).decode()}
    post = Mock(return_value=response)
    monkeypatch.setattr("requests.post", post)
    monkeypatch.delenv("OLLAMA_API_URL", raising=False)

    images = gen_image("a cat", npc=npc)

    assert len(images) == 1
    post.assert_called_once()
    assert post.call_args.args[0] == f"{npc.api_url}/api/generate"


def test_gen_image_uses_npc_openai_api_url(monkeypatch):
    npc = SimpleNamespace(
        provider="openai",
        model="gpt-image-1",
        api_url="https://openai-proxy.example.test/v1",
    )
    png = BytesIO()
    Image.new("RGB", (4, 4)).save(png, format="PNG")
    item = SimpleNamespace(b64_json=base64.b64encode(png.getvalue()).decode(), url=None)
    client = Mock()
    client.images.generate.return_value = SimpleNamespace(data=[item])
    openai_class = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=openai_class))

    images = gen_image("a cat", npc=npc, api_key="test-key")

    assert len(images) == 1
    openai_class.assert_called_once_with(api_key="test-key", base_url=npc.api_url)

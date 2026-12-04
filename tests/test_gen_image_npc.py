import base64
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

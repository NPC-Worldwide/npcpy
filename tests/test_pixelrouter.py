"""Pixel Router image generation tests through npcpy.gen.image_gen."""

from unittest.mock import Mock

import pytest
from PIL import Image

from npcpy.gen import image_gen


def test_render(monkeypatch):
    job = dict(id="live_" + "a" * 36, status="pending", sandbox=False)
    post = Mock(return_value=Mock(headers={}))
    post.return_value.json.return_value = job
    get = Mock()
    get.return_value.json.return_value = dict(
        job,
        status="completed",
        type="image",
        cost_usd=0.01,
        model="studio/model",
        output="https://example.org/image",
    )
    monkeypatch.setattr(image_gen.requests, "post", post)
    monkeypatch.setattr(image_gen.requests, "get", get)
    monkeypatch.setattr(image_gen.time, "sleep", lambda _: None)
    monkeypatch.setattr(image_gen, "_pixelrouter_download", lambda _: Image.new("RGB", (16, 9)))

    result = image_gen.generate_image(
        "lake", model="auto", provider="pixelrouter", width=1280, height=720,
        api_key="pr_live_fixture"
    )
    assert len(result) == 1
    assert result[0].size == (16, 9)
    assert post.call_count == get.call_count == 1
    assert post.call_args.kwargs["json"]["aspect_ratio"] == "16:9"
    assert post.call_args.kwargs["headers"]["Idempotency-Key"]
    assert get.call_args.args[0].endswith(job["id"])


def test_no_charge_for_invalid_dimensions():
    with pytest.raises(ValueError, match="width"):
        image_gen.generate_image(
            "lake", model="auto", provider="pixelrouter", width=1280, height=None,
            api_key="pr_live_fixture"
        )

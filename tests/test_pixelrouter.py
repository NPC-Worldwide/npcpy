import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location(
    "pixelrouter", Path(__file__).parents[1] / "npcpy/gen/pixelrouter.py"
)
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)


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
    monkeypatch.setattr(pr.requests, "post", post)
    monkeypatch.setattr(pr.requests, "get", get)
    monkeypatch.setattr(pr.time, "sleep", lambda _: None)
    monkeypatch.setattr(pr, "_download", lambda _: Image.new("RGB", (16, 9)))
    assert pr.render_image("lake", "auto", 1280, 720, "pr_live_fixture").size == (16, 9)
    assert post.call_count == get.call_count == 1
    assert post.call_args.kwargs["json"]["aspect_ratio"] == "16:9"
    assert post.call_args.kwargs["headers"]["Idempotency-Key"]
    assert get.call_args.args[0].endswith(job["id"])


def test_no_charge_for_invalid_dimensions():
    with pytest.raises(ValueError, match="width"):
        pr.render_image("lake", "auto", 1280, None, "pr_live_fixture")

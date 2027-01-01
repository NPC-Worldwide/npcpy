import base64
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

from npcpy import llm_funcs, npc_sysenv
from npcpy.gen import video_gen


def _install_fake_omni_genai(monkeypatch, calls, video_bytes=b"omni-mp4", return_empty=False):
    class FakeInteractions:
        def create(self, **kwargs):
            calls["create_kwargs"] = kwargs
            if return_empty:
                return SimpleNamespace(output_video=None)
            encoded = base64.b64encode(video_bytes).decode("ascii")
            return SimpleNamespace(output_video=SimpleNamespace(data=encoded))

    class FakeModels:
        def list(self):
            return []

    class FakeClient:
        def __init__(self, api_key=None):
            calls["api_key"] = api_key
            self.interactions = FakeInteractions()
            self.models = FakeModels()

    genai_module = ModuleType("google.genai")
    genai_module.Client = FakeClient
    google_module = ModuleType("google")
    google_module.genai = genai_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)


def test_generate_video_gemini_writes_decoded_video(monkeypatch, tmp_path):
    calls = {}
    _install_fake_omni_genai(monkeypatch, calls, video_bytes=b"fake-video-bytes")
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    output = tmp_path / "gemini.mp4"

    result = video_gen.generate_video_gemini(
        "A misty pine forest at sunrise",
        output_path=str(output),
        api_key="explicit-key",
    )

    assert result == str(output)
    assert output.read_bytes() == b"fake-video-bytes"
    assert calls["api_key"] == "explicit-key"
    assert calls["create_kwargs"] == {
        "model": "gemini-omni-1.2-flash",
        "input": "A misty pine forest at sunrise",
    }


def test_generate_video_gemini_default_output_path_and_env_key(monkeypatch, tmp_path):
    calls = {}
    _install_fake_omni_genai(monkeypatch, calls)
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    monkeypatch.setattr(npc_sysenv, "get_videos_dir", lambda: str(tmp_path))

    result = video_gen.generate_video_gemini("A boat on calm water")

    assert calls["api_key"] == "env-key"
    assert os.path.dirname(result) == str(tmp_path)
    assert result.endswith("_gemini.mp4")
    assert os.path.isfile(result)


def test_generate_video_gemini_default_output_path_does_not_overwrite(
    monkeypatch, tmp_path
):
    calls = {}
    _install_fake_omni_genai(monkeypatch, calls)
    monkeypatch.setattr(npc_sysenv, "get_videos_dir", lambda: str(tmp_path))

    paths = [
        video_gen.generate_video_gemini(prompt)
        for prompt in (
            "A cat runs through the forest",
            "A cat runs through the meadow",
            "A cat runs through the forest",
        )
    ]

    assert len(set(paths)) == 3
    assert all(os.path.dirname(path) == str(tmp_path) for path in paths)
    assert all(os.path.isfile(path) for path in paths)
    assert all(path.endswith("_gemini.mp4") for path in paths)


def test_generate_video_gemini_raises_when_no_video_data(monkeypatch, tmp_path):
    calls = {}
    _install_fake_omni_genai(monkeypatch, calls, return_empty=True)

    with pytest.raises(RuntimeError, match="no video data"):
        video_gen.generate_video_gemini(
            "A boat on calm water",
            output_path=str(tmp_path / "empty.mp4"),
            api_key="k",
        )


def test_gen_video_gemini_defaults_to_omni(monkeypatch, tmp_path):
    calls = {}
    _install_fake_omni_genai(monkeypatch, calls)
    output = tmp_path / "out.mp4"

    result = llm_funcs.gen_video(
        "A cat runs",
        provider="gemini",
        output_path=str(output),
        api_key="explicit-key",
    )

    assert calls["api_key"] == "explicit-key"
    assert calls["create_kwargs"]["model"] == "gemini-omni-1.2-flash"
    assert str(output) in result["output"]
    assert output.is_file()


def test_serve_video_models_and_generate_video_default_to_omni(monkeypatch, tmp_path):
    calls = {}
    _install_fake_omni_genai(monkeypatch, calls)
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    from npcpy import serve

    client = serve.app.test_client()

    models_resp = client.get("/api/video_models")
    assert models_resp.status_code == 200
    models = models_resp.get_json()["models"]
    gemini_models = [m["value"] for m in models if m["provider"] == "gemini"]
    assert gemini_models == ["gemini-omni-1.2-flash"]
    assert not any("veo-" in m["value"] for m in models)

    captured = {}

    def fake_gen_video(**kwargs):
        captured.update(kwargs)
        with open(kwargs["output_path"], "wb") as f:
            f.write(b"mp4data")
        return {"output": f"Video generated at {kwargs['output_path']}"}

    monkeypatch.setattr(serve, "gen_video", fake_gen_video)

    resp = client.post(
        "/api/generate_video",
        json={
            "prompt": "A sunrise over mountains",
            "output_dir": str(tmp_path),
            "negative_prompt": "blurry",
        },
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    assert captured["model"] == "gemini-omni-1.2-flash"
    assert captured["provider"] == "gemini"
    assert "negative_prompt" not in captured


def test_serve_generate_video_preserves_none_model_for_non_gemini_provider(monkeypatch, tmp_path):
    from npcpy import serve

    client = serve.app.test_client()
    captured = {}

    def fake_gen_video(**kwargs):
        captured.update(kwargs)
        with open(kwargs["output_path"], "wb") as f:
            f.write(b"mp4data")
        return {"output": f"Video generated at {kwargs['output_path']}"}

    monkeypatch.setattr(serve, "gen_video", fake_gen_video)

    resp = client.post(
        "/api/generate_video",
        json={
            "prompt": "A sunrise over mountains",
            "provider": "minimax",
            "model": None,
            "output_dir": str(tmp_path),
        },
    )
    assert resp.status_code == 200
    assert captured["provider"] == "minimax"
    assert captured["model"] is None

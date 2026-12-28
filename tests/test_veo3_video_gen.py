import os
import sys
from types import ModuleType, SimpleNamespace

from npcpy import llm_funcs, npc_sysenv
from npcpy.gen import video_gen


def _install_fake_genai(monkeypatch, created):
    class FakeVideo:
        def save(self, path):
            with open(path, "wb") as handle:
                handle.write(b"mp4")

    class FakeModels:
        def generate_videos(self, **kwargs):
            return SimpleNamespace(
                done=True,
                result=SimpleNamespace(
                    generated_videos=[SimpleNamespace(video=FakeVideo())]
                ),
            )

    class FakeClient:
        def __init__(self, api_key=None):
            created.append(api_key)
            self.models = FakeModels()
            self.files = SimpleNamespace(download=lambda file: None)

    types_module = ModuleType("google.genai.types")
    types_module.GenerateVideosConfig = lambda: SimpleNamespace(negative_prompt=None)
    genai_module = ModuleType("google.genai")
    genai_module.Client = FakeClient
    genai_module.types = types_module
    google_module = ModuleType("google")
    google_module.genai = genai_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_module)


def test_generate_video_veo3_uses_explicit_api_key(monkeypatch, tmp_path):
    created = []
    _install_fake_genai(monkeypatch, created)
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    output = tmp_path / "video.mp4"

    result = video_gen.generate_video_veo3(
        "A cat runs",
        model="veo-3.0-generate-preview",
        output_path=str(output),
        api_key="explicit-key",
    )

    assert result == str(output)
    assert created == ["explicit-key"]


def test_generate_video_veo3_default_output_path_does_not_overwrite(
    monkeypatch, tmp_path
):
    _install_fake_genai(monkeypatch, [])
    monkeypatch.setattr(npc_sysenv, "get_videos_dir", lambda: str(tmp_path))

    paths = [
        video_gen.generate_video_veo3(prompt, model="veo-3.0-generate-preview")
        for prompt in (
            "A cat runs through the forest",
            "A cat runs through the meadow",
            "A cat runs through the forest",
        )
    ]

    assert len(set(paths)) == 3
    assert all(os.path.dirname(path) == str(tmp_path) for path in paths)
    assert all(os.path.isfile(path) for path in paths)
    assert all(path.endswith("_veo3.mp4") for path in paths)


def test_gen_video_gemini_forwards_api_key(monkeypatch, tmp_path):
    created = []
    _install_fake_genai(monkeypatch, created)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    output = tmp_path / "video.mp4"

    result = llm_funcs.gen_video(
        "A cat runs",
        model="veo-3.0-generate-preview",
        provider="gemini",
        output_path=str(output),
        api_key="explicit-key",
    )

    assert created == ["explicit-key"]
    assert str(output) in result["output"]

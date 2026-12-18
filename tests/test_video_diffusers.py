import sys
from types import SimpleNamespace

import numpy as np

from npcpy import llm_funcs, npc_sysenv
from npcpy.gen.video_gen import generate_video_diffusers


def _mock_diffusers_stack(monkeypatch, calls):
    class Pipeline:
        scheduler = SimpleNamespace(config={})

        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["model_id"] = model_id
            calls["from_pretrained_kwargs"] = kwargs
            return cls()

        def to(self, device):
            calls["device"] = device
            return self

        def __call__(self, prompt, **kwargs):
            return SimpleNamespace(frames=np.zeros((1, 1, 8, 8, 3)))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="float32"))
    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            DiffusionPipeline=Pipeline,
            DPMSolverMultistepScheduler=SimpleNamespace(from_config=lambda config: None),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            VideoWriter=lambda *args: SimpleNamespace(
                isOpened=lambda: True, write=lambda frame: None, release=lambda: None
            ),
            VideoWriter_fourcc=lambda *args: 0,
            cvtColor=lambda frame, code: frame,
            COLOR_RGB2BGR=0,
        ),
    )


def test_generate_video_diffusers_uses_requested_model_and_valid_default_device(
    monkeypatch, tmp_path
):
    calls = {}
    _mock_diffusers_stack(monkeypatch, calls)
    monkeypatch.setattr(npc_sysenv, "get_videos_dir", lambda: str(tmp_path))

    generate_video_diffusers("a cat jumping", model="cerspense/zeroscope_v2_576w")

    assert calls["model_id"] == "cerspense/zeroscope_v2_576w"
    assert calls["device"] == "cpu"


def test_generate_video_diffusers_falls_back_to_default_model_when_none(
    monkeypatch, tmp_path
):
    calls = {}
    _mock_diffusers_stack(monkeypatch, calls)
    monkeypatch.setattr(npc_sysenv, "get_videos_dir", lambda: str(tmp_path))

    generate_video_diffusers("a cat jumping", model=None, device="cuda")

    assert calls["model_id"] == "damo-vilab/text-to-video-ms-1.7b"
    assert calls["device"] == "cuda"


def test_gen_video_gemini_fallback_does_not_pass_veo_model_to_diffusers(
    monkeypatch, tmp_path
):
    calls = {}
    _mock_diffusers_stack(monkeypatch, calls)
    monkeypatch.setattr(npc_sysenv, "get_videos_dir", lambda: str(tmp_path))

    def fail_veo3(**kwargs):
        raise RuntimeError("veo unavailable")

    monkeypatch.setattr(llm_funcs, "generate_video_veo3", fail_veo3)

    result = llm_funcs.gen_video(
        prompt="a cat jumping",
        model="veo-3.1-generate-preview",
        provider="gemini",
        output_path=str(tmp_path / "out.mp4"),
    )

    assert "Video generated at" in result["output"]
    assert calls["model_id"] == "damo-vilab/text-to-video-ms-1.7b"

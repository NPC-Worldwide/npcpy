import sys
from types import SimpleNamespace

import numpy as np
import pytest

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


@pytest.mark.parametrize("model", [None, ""])
def test_gen_video_diffusers_requires_a_model(monkeypatch, tmp_path, model):
    calls = {}
    _mock_diffusers_stack(monkeypatch, calls)
    monkeypatch.setattr(npc_sysenv, "get_videos_dir", lambda: str(tmp_path))

    with pytest.raises(ValueError, match="No diffusers video model specified"):
        llm_funcs.gen_video("a cat jumping", model=model, provider="diffusers")

    assert calls == {}


def test_gen_video_gemini_failure_is_raised(monkeypatch, tmp_path):
    calls = {}
    _mock_diffusers_stack(monkeypatch, calls)

    def fail_gemini(**kwargs):
        raise RuntimeError("gemini unavailable")

    monkeypatch.setattr(llm_funcs, "generate_video_gemini", fail_gemini)

    with pytest.raises(RuntimeError, match="gemini unavailable"):
        llm_funcs.gen_video(
            prompt="a cat jumping",
            model="gemini-omni-1.2-flash",
            provider="gemini",
            output_path=str(tmp_path / "out.mp4"),
        )

    assert calls == {}

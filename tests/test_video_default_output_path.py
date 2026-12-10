import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from npcpy import npc_sysenv
from npcpy.gen.video_gen import generate_video_diffusers, generate_video_minimax


@pytest.fixture
def videos_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(npc_sysenv, "get_videos_dir", lambda: str(tmp_path))
    return str(tmp_path)


def test_minimax_default_output_path_does_not_overwrite(monkeypatch, videos_dir):
    class Response:
        content = b"mp4"

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "task_id": "task-1",
                "status": "success",
                "video_url": "https://cdn.example/video.mp4",
            }

    monkeypatch.setattr("requests.post", lambda url, **kwargs: Response())
    monkeypatch.setattr("requests.get", lambda url, **kwargs: Response())

    paths = [
        generate_video_minimax(prompt, api_key="secret")
        for prompt in ("A cat runs", "A dog sleeps", "A dog sleeps")
    ]

    assert len(set(paths)) == 3
    assert all(os.path.dirname(path) == videos_dir for path in paths)
    assert all(os.path.isfile(path) for path in paths)


def test_diffusers_default_output_path_sanitizes_prompt(monkeypatch, videos_dir):
    written = []

    class Pipeline:
        scheduler = SimpleNamespace(config={})

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def to(self, device):
            return self

        def __call__(self, prompt, **kwargs):
            return SimpleNamespace(frames=np.zeros((1, 1, 8, 8, 3)))

    def video_writer(path, *args):
        written.append(path)
        return SimpleNamespace(
            isOpened=lambda: True, write=lambda frame: None, release=lambda: None
        )

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32=None))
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
            VideoWriter=video_writer,
            VideoWriter_fourcc=lambda *args: 0,
            cvtColor=lambda frame, code: frame,
            COLOR_RGB2BGR=0,
        ),
    )

    paths = [generate_video_diffusers("AC/DC on stage", "model") for _ in range(2)]

    assert paths == written
    assert paths[0] != paths[1]
    assert all(os.path.dirname(path) == videos_dir for path in paths)

import os
from unittest.mock import patch

from PIL import Image

from npcpy.data.image import capture_screenshot
from npcpy.memory.knowledge_index import _ensure_index_db, upsert_directory, get_known_directories


def _fake_capture_linux(tmp_path):
    """Patch subprocess.run in npcpy.data.image so capture_screenshot produces a 2x2 PNG."""
    def fake_run(cmd, *args, **kwargs):
        class Res:
            returncode = 0
        if isinstance(cmd, list) and cmd and cmd[0] == "which":
            return Res()
        # cmd is ["grim", tmp] when full=True
        target = cmd[-1]
        Image.new("RGB", (2, 2), color="blue").save(target, "PNG")
        return Res()
    return fake_run


def test_capture_screenshot_bare_relative_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with patch("npcpy.data.image.platform.system", return_value="Linux"), \
         patch("npcpy.data.image.subprocess.run", side_effect=_fake_capture_linux(tmp_path)):
        result = capture_screenshot(path="shot.png", full=True)

    assert result is not None
    assert (tmp_path / "shot.png").exists()
    assert result["path"] == "shot.png"


def test_capture_screenshot_tilde_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    with patch("npcpy.data.image.platform.system", return_value="Linux"), \
         patch("npcpy.data.image.subprocess.run", side_effect=_fake_capture_linux(tmp_path)):
        result = capture_screenshot(path="~/shots/shot.png", full=True)

    expected = os.path.join(str(tmp_path), "shots", "shot.png")
    assert result is not None
    assert os.path.exists(expected)
    assert result["path"] == expected


def test_ensure_index_db_bare_relative_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _ensure_index_db("knowledge.db")
    assert (tmp_path / "knowledge.db").exists()

    upsert_directory("knowledge.db", str(tmp_path), memory_count=1, link_count=0)
    dirs = get_known_directories("knowledge.db")
    assert len(dirs) == 1
    assert dirs[0]["directory"] == str(tmp_path)

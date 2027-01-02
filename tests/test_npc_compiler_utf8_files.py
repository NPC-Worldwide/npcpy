"""Team markdown, the file tools and ensure_shebang read and write UTF-8 on every platform.

On Windows, open() without an encoding uses the ANSI code page (cp1252 on most
machines), so an AGENTS.md with an em dash became "â€”" in the directive, and
Chinese text raised UnicodeDecodeError while the team loaded. The fixture below
gives open() that default everywhere, so these tests fail the same way on Linux.
"""
import builtins

import pytest

from npcpy.npc_compiler import Team, _tool_edit_file, _tool_load_file, ensure_shebang

DIRECTIVE = "Check every change — carefully. 把文本翻译成中文。"


@pytest.fixture
def windows_default_encoding(monkeypatch):
    real_open = builtins.open

    def cp1252_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = "cp1252"
        return real_open(file, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", cp1252_open)


def _project(tmp_path):
    team_dir = tmp_path / "proj" / "npc_team"
    team_dir.mkdir(parents=True)
    (team_dir / "t.ctx").write_text("model: gpt-4\nprovider: openai\n", encoding="utf-8")
    return team_dir


@pytest.mark.parametrize("md_name", ["agents.md", "AGENTS.md", "CLAUDE.md"])
def test_h2_agents_keep_non_ascii_directives(tmp_path, windows_default_encoding, md_name):
    team_dir = _project(tmp_path)
    (team_dir.parent / md_name).write_text(f"## reviewer\n{DIRECTIVE}\n", encoding="utf-8")

    team = Team(team_path=str(team_dir))

    assert team.npcs["reviewer"].primary_directive == DIRECTIVE


def test_agents_directory_keeps_non_ascii_directives(tmp_path, windows_default_encoding):
    team_dir = _project(tmp_path)
    (team_dir.parent / "agents").mkdir()
    (team_dir.parent / "agents" / "writer.md").write_text(DIRECTIVE, encoding="utf-8")

    team = Team(team_path=str(team_dir))

    assert team.npcs["writer"].primary_directive.strip() == DIRECTIVE


def test_file_tools_round_trip_non_ascii_text(tmp_path, windows_default_encoding):
    path = tmp_path / "notes.md"

    assert not _tool_edit_file(str(path), "create", new_text="Résumé — ").startswith("Error")
    assert not _tool_edit_file(str(path), "append", new_text="第一").startswith("Error")
    assert not _tool_edit_file(str(path), "replace", new_text="第二", old_text="第一").startswith("Error")

    assert path.read_text(encoding="utf-8") == "Résumé — 第二"
    assert _tool_load_file(str(path)).endswith("---\nRésumé — 第二")


def test_ensure_shebang_keeps_utf8_content(tmp_path, windows_default_encoding):
    path = tmp_path / "helper.jinx"
    path.write_text(f"jinx_name: helper\ndescription: {DIRECTIVE}\n", encoding="utf-8")

    ensure_shebang(str(path))

    text = path.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env npc-jinx")
    assert DIRECTIVE in text

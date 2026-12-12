from pathlib import Path

import pytest
import yaml

from npcpy.convert import _cli_agents_to_npc


@pytest.mark.parametrize("description", ["Note with marker", "Note with --- marker"])
def test_agents_to_npc_preserves_frontmatter_and_directive(tmp_path, description):
    source = tmp_path / "agents.md"
    directive = "Check the report.\n\n---\n\nSummarize the findings."
    source.write_text(
        f"---\ndescription: {description}\n"
        "name: reviewer\nmodel: example-model\nprovider: example-provider\n"
        "tools:\n  - search\n  - summarize\n"
        f"---\n\n{directive}\n",
        encoding="utf-8",
    )
    output = tmp_path / "npc_team"

    assert _cli_agents_to_npc([str(source), "--out-dir", str(output)]) == 0

    (npc_file,) = output.glob("*.npc")
    assert yaml.safe_load(npc_file.read_text(encoding="utf-8")) == {
        "name": "reviewer",
        "model": "example-model",
        "provider": "example-provider",
        "jinxes": ["search", "summarize"],
        "primary_directive": directive,
    }


def test_jinx_to_skill_keeps_code_of_steps_with_the_same_file_name(tmp_path):
    from npcpy.convert import jinx_to_skill, skill_to_jinx

    jinx = tmp_path / "pipeline.jinx"
    jinx.write_text(
        yaml.safe_dump(
            {
                "jinx_name": "pipeline",
                "description": "Two steps whose names slugify alike.",
                "inputs": [],
                "steps": [
                    {"name": "run", "engine": "python", "code": "print('first')"},
                    {"name": "run", "engine": "python", "code": "print('second')"},
                    {"name": "a/b", "engine": "python", "code": "print('third')"},
                    {"name": "a b", "engine": "python", "code": "print('fourth')"},
                ],
            }
        ),
        encoding="utf-8",
    )

    skill_md = jinx_to_skill(str(jinx), str(tmp_path / "skills"))
    skill_dir = tmp_path / "skills" / "pipeline"

    written = sorted(p.read_text(encoding="utf-8").strip() for p in skill_dir.glob("*.py"))
    assert written == ["print('first')", "print('fourth')", "print('second')", "print('third')"]

    rebuilt = yaml.safe_load(
        Path(skill_to_jinx(skill_md, str(tmp_path / "back"))).read_text(encoding="utf-8")
    )
    assert [step["code"].strip() for step in rebuilt["steps"]] == [
        "print('first')",
        "print('second')",
        "print('third')",
        "print('fourth')",
    ]


def test_jinx_to_skill_step_file_names_differ_beyond_letter_case(tmp_path):
    from npcpy.convert import jinx_to_skill

    jinx = tmp_path / "cased.jinx"
    jinx.write_text(
        yaml.safe_dump(
            {
                "jinx_name": "cased",
                "steps": [
                    {"name": "Run_2", "engine": "python", "code": "print(1)"},
                    {"name": "run", "engine": "python", "code": "print(2)"},
                    {"name": "run", "engine": "python", "code": "print(3)"},
                ],
            }
        ),
        encoding="utf-8",
    )

    jinx_to_skill(str(jinx), str(tmp_path / "skills"))
    names = [p.name.lower() for p in (tmp_path / "skills" / "cased").glob("*.py")]

    assert len(names) == len(set(names)) == 3

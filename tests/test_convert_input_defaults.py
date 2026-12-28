"""Input defaults survive a .jinx -> skill -> .jinx round trip."""

import yaml

from npcpy.convert import jinx_to_skill, skill_to_jinx

INPUTS = [
    {"count": 5},
    {"ratio": 0.5},
    {"verbose": False},
    {"model": None},
    {"paths": ["a", "b"]},
    {"text": "line one\nline two"},
    {"hint": "use `ls` (default: `pwd`)"},
    {"quote": "it's \"quoted\""},
    {"empty": ""},
    {"number_text": "5"},
]


def test_input_defaults_round_trip(tmp_path):
    jinx = tmp_path / "demo.jinx"
    jinx.write_text(
        yaml.safe_dump({"jinx_name": "demo", "description": "Demo", "inputs": INPUTS, "steps": []}),
        encoding="utf-8",
    )

    skill = jinx_to_skill(str(jinx), str(tmp_path / "skills"))
    result = skill_to_jinx(skill, str(tmp_path / "out"))

    with open(result, encoding="utf-8") as f:
        assert yaml.safe_load(f)["inputs"] == INPUTS


def test_handwritten_defaults_are_kept_as_text(tmp_path):
    skill = tmp_path / "SKILL.md"
    skill.write_text(
        "---\nname: demo\ndescription: Demo\n---\n\n"
        "## Inputs\n\n- `path` (default: `./src`)\n- `more` (default: `...`)\n- `query`\n",
        encoding="utf-8",
    )

    result = skill_to_jinx(str(skill), str(tmp_path / "out"))

    with open(result, encoding="utf-8") as f:
        assert yaml.safe_load(f)["inputs"] == [{"path": "./src"}, {"more": "..."}, {"query": ""}]

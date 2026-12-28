"""Markdown agents may write their tools as one comma-separated string."""

import pytest
import yaml

from npcpy.convert import agents_to_npc
from npcpy.npc_compiler import Team, agent_tool_names


@pytest.mark.parametrize(
    ("frontmatter", "names"),
    [
        ({"tools": "Read, Grep"}, ["Read", "Grep"]),
        ({"tools": "Bash(git diff:*, git log:*), Read"}, ["Bash(git diff:*, git log:*)", "Read"]),
        ({"jinxes": "read"}, ["read"]),
        ({"tools": ["read", " grep ", ""]}, ["read", "grep"]),
        ({"tools": None}, None),
        ({}, None),
    ],
)
def test_agent_tool_names(frontmatter, names):
    assert agent_tool_names(frontmatter) == names


@pytest.fixture
def project(tmp_path):
    agents = tmp_path / "agents"
    agents.mkdir()
    (agents / "reviewer.md").write_text(
        "---\nname: reviewer\ntools: read, grep\n---\nReview the code.\n", encoding="utf-8"
    )
    return tmp_path


def test_agents2npc_keeps_the_tools(project):
    (path,) = agents_to_npc(str(project / "agents"), str(project / "out"))

    with open(path, encoding="utf-8") as f:
        assert yaml.safe_load(f)["jinxes"] == ["read", "grep"]


def test_team_agent_is_limited_to_its_tools(project):
    jinxes = project / "npc_team" / "jinxes"
    jinxes.mkdir(parents=True)
    (project / "npc_team" / "t.ctx").write_text("model: gpt-4\nprovider: openai\n")
    for name in ("read", "grep", "sh"):
        (jinxes / f"{name}.jinx").write_text(
            f"jinx_name: {name}\ndescription: {name}\ninputs: []\n"
            "steps:\n- name: run\n  engine: python\n  code: output = 1\n"
        )

    team = Team(team_path=str(project / "npc_team"))

    assert set(team.npcs["reviewer"].jinxes_dict) == {"read", "grep"}

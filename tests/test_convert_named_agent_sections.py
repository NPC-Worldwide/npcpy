import yaml

from npcpy.convert import _cli_agents_to_npc

NAMED_AGENT = (
    "---\n"
    "name: reviewer\n"
    "model: example-model\n"
    "provider: example-provider\n"
    "tools:\n"
    "  - search\n"
    "---\n\n"
    "You review pull requests for this project.\n\n"
    "## Build\n\n"
    "Run `make build`.\n\n"
    "## Style\n\n"
    "Keep functions small.\n"
)

MULTI_AGENT = (
    "---\n"
    "model: example-model\n"
    "---\n\n"
    "## builder\n\n"
    "Build the project.\n\n"
    "## stylist\n\n"
    "Keep functions small.\n"
)


def test_named_agent_keeps_its_sections_in_one_npc(tmp_path):
    source = tmp_path / "CLAUDE.md"
    source.write_text(NAMED_AGENT, encoding="utf-8")
    output = tmp_path / "npc_team"

    assert _cli_agents_to_npc([str(source), "--out-dir", str(output)]) == 0

    (npc_file,) = sorted(output.glob("*.npc"))
    assert npc_file.name == "reviewer.npc"
    assert yaml.safe_load(npc_file.read_text(encoding="utf-8")) == {
        "name": "reviewer",
        "primary_directive": (
            "You review pull requests for this project.\n\n"
            "## Build\n\n"
            "Run `make build`.\n\n"
            "## Style\n\n"
            "Keep functions small."
        ),
        "model": "example-model",
        "provider": "example-provider",
        "jinxes": ["search"],
    }


def test_unnamed_file_still_splits_one_agent_per_heading(tmp_path):
    source = tmp_path / "agents.md"
    source.write_text(MULTI_AGENT, encoding="utf-8")
    output = tmp_path / "npc_team"

    assert _cli_agents_to_npc([str(source), "--out-dir", str(output)]) == 0

    written = {path.name: yaml.safe_load(path.read_text(encoding="utf-8")) for path in output.glob("*.npc")}
    assert written == {
        "builder.npc": {
            "name": "builder",
            "primary_directive": "Build the project.",
            "model": "example-model",
        },
        "stylist.npc": {
            "name": "stylist",
            "primary_directive": "Keep functions small.",
            "model": "example-model",
        },
    }

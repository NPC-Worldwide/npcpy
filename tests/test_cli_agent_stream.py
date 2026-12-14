import json

import pytest

from npcpy.gen import cli_agent

CLAUDE_EVENTS = [
    {"type": "system", "subtype": "init", "session_id": "s-claude"},
    {"type": "assistant", "parent_tool_use_id": None, "session_id": "s-claude",
     "message": {"content": [{"type": "text", "text": "Let me check."},
                             {"type": "tool_use", "name": "Bash", "input": {}}]}},
    {"type": "assistant", "parent_tool_use_id": None, "session_id": "s-claude",
     "message": {"content": [{"type": "text", "text": "All good."}]}},
    {"type": "result", "subtype": "success", "result": "All good.", "session_id": "s-claude",
     "total_cost_usd": 0.0342, "usage": {"input_tokens": 1270, "output_tokens": 185}},
]

CODEX_EVENTS = [
    {"type": "thread.started", "thread_id": "s-codex"},
    {"type": "turn.started"},
    {"type": "item.completed", "item": {"id": "item_0", "type": "reasoning", "text": "thinking"}},
    {"type": "item.completed", "item": {"id": "item_1", "type": "agent_message", "text": "All good."}},
    {"type": "turn.completed",
     "usage": {"input_tokens": 1270, "cached_input_tokens": 0, "output_tokens": 185}},
]


def _step_finish(tokens_in, tokens_out, cost):
    return {"type": "step_finish", "sessionID": "s-opencode",
            "part": {"type": "step-finish", "cost": cost,
                     "tokens": {"input": tokens_in, "output": tokens_out}}}


OPENCODE_EVENTS = [
    {"type": "step_start", "sessionID": "s-opencode", "part": {"type": "step-start"}},
    {"type": "text", "sessionID": "s-opencode", "part": {"type": "text", "text": "All good."}},
    _step_finish(1000, 100, 0.03),
    _step_finish(270, 85, 0.0042),
]


@pytest.mark.parametrize("provider,events,cost", [
    ("claude_code", CLAUDE_EVENTS, 0.0342),
    ("codex", CODEX_EVENTS, 0.0),
    ("opencode", OPENCODE_EVENTS, 0.0342),
])
def test_stream_parser_reads_cli_events(provider, events, cost):
    parser = cli_agent._STREAM_PARSERS[provider]()
    for event in events:
        parser.feed(json.dumps(event))
    result = parser.finalize()

    assert result.text == "All good."
    assert result.usage == {"input_tokens": 1270, "output_tokens": 185}
    assert result.session_id == f"s-{provider.split('_')[0]}"
    assert result.cost == pytest.approx(cost)


def test_claude_parser_keeps_assistant_text_without_a_result_event():
    parser = cli_agent._ClaudeStreamParser()
    for event in CLAUDE_EVENTS[:-1]:
        parser.feed(json.dumps(event))

    assert parser.finalize().text == "Let me check.\nAll good."


def test_run_cli_agent_claude_passes_system_prompt_on_first_turn(monkeypatch):
    captured = {}

    def fake_run(cmd, parser, verbose=False):
        captured["cmd"] = cmd
        return {"response": "ok", "output": "ok", "messages": [], "usage": {}, "session_id": None}

    monkeypatch.setattr(cli_agent, "_run_subprocess_parsed", fake_run)

    result = cli_agent.run_cli_agent("claude_code", "hello", system_prompt="Be concise")

    cmd = captured["cmd"]
    assert "--system-prompt" in cmd
    assert cmd[cmd.index("--system-prompt") + 1] == "Be concise"
    assert "--session-id" in cmd
    assert "--resume" not in cmd
    assert result["session_id"] == cmd[cmd.index("--session-id") + 1]


def test_run_cli_agent_claude_resumes_existing_session(monkeypatch):
    captured = {}

    def fake_run(cmd, parser, verbose=False):
        captured["cmd"] = cmd
        return {"response": "ok", "output": "ok", "messages": [], "usage": {}, "session_id": "s-claude"}

    monkeypatch.setattr(cli_agent, "_run_subprocess_parsed", fake_run)

    result = cli_agent.run_cli_agent(
        "claude_code", "follow up", system_prompt="Be concise", session_id="s-claude"
    )

    cmd = captured["cmd"]
    assert "--resume" in cmd
    assert cmd[cmd.index("--resume") + 1] == "s-claude"
    assert "--session-id" not in cmd
    assert "--system-prompt" not in cmd
    assert result["session_id"] == "s-claude"

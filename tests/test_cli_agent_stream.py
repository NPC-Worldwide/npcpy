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


def test_stream_parsers_tolerate_null_json_fields():
    claude = cli_agent._ClaudeStreamParser()
    for line in [
        "null",
        json.dumps({"type": "system", "session_id": "s-claude"}),
        json.dumps({"type": "assistant", "message": None}),
        json.dumps({"type": "assistant", "message": {"content": None}}),
        json.dumps({"type": "assistant", "message": {"content": [None, {"type": "text", "text": None}, {"type": "text", "text": "hello"}]}}),
        json.dumps({"type": "result", "result": None, "total_cost_usd": None, "usage": None}),
        json.dumps({"type": "result", "result": "done", "total_cost_usd": None, "usage": {"input_tokens": None, "output_tokens": 5}}),
    ]:
        claude.feed(line)
    res = claude.finalize()
    assert res.text == "done"
    assert res.session_id == "s-claude"
    assert res.cost == 0.0
    assert res.usage == {"input_tokens": 0, "output_tokens": 5}

    opencode = cli_agent._OpencodeStreamParser()
    for line in [
        "null",
        json.dumps({"type": "text", "sessionID": "s-oc", "part": None}),
        json.dumps({"type": "text", "sessionID": "s-oc", "part": {"text": None}}),
        json.dumps({"type": "text", "sessionID": "s-oc", "part": {"text": "ok"}}),
        json.dumps({"type": "step_finish", "sessionID": "s-oc", "part": None}),
        json.dumps({"type": "step_finish", "sessionID": "s-oc", "part": {"tokens": None, "cost": None}}),
        json.dumps({"type": "step_finish", "sessionID": "s-oc", "part": {"tokens": {"input": None, "output": 7}, "cost": None}}),
    ]:
        opencode.feed(line)
    res = opencode.finalize()
    assert res.text == "ok"
    assert res.session_id == "s-oc"
    assert res.cost == 0.0
    assert res.usage == {"input_tokens": 0, "output_tokens": 7}

    codex = cli_agent._CodexStreamParser()
    for line in [
        "null",
        json.dumps({"type": "thread.started", "thread_id": "s-codex"}),
        json.dumps({"type": "item.completed", "item": None}),
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": None}}),
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}}),
        json.dumps({"type": "turn.completed", "usage": None}),
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": None}}),
    ]:
        codex.feed(line)
    res = codex.finalize()
    assert res.text == "ok"
    assert res.session_id == "s-codex"
    assert res.usage == {"input_tokens": 3, "output_tokens": 0}

    kimi = cli_agent._KimiStreamParser()
    for line in [
        "null",
        json.dumps({"type": "system", "session_id": "s-kimi"}),
        json.dumps({"type": "text", "text": None}),
        json.dumps({"type": "text", "text": "ok"}),
        json.dumps({"type": "usage", "input_tokens": None, "output_tokens": 4}),
    ]:
        kimi.feed(line)
    res = kimi.finalize()
    assert res.text == "ok"
    assert res.session_id == "s-kimi"
    assert res.usage == {"input_tokens": 0, "output_tokens": 4}


def test_run_subprocess_parsed_does_not_abort_on_null_fields(monkeypatch):
    import io

    lines = [
        json.dumps({"type": "system", "session_id": "s-claude"}),
        json.dumps({"type": "assistant", "message": None}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "All good."}]}}),
        json.dumps({"type": "result", "result": "All good.", "total_cost_usd": None, "usage": None}),
    ]

    class FakeProc:
        def __init__(self):
            self.stdout = io.StringIO("\n".join(lines) + "\n")
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr(cli_agent.subprocess, "Popen", lambda *a, **kw: FakeProc())

    result = cli_agent._run_subprocess_parsed(["claude"], cli_agent._ClaudeStreamParser())
    assert result["response"] == "All good."
    assert result["output"] == "All good."
    assert result["session_id"] == "s-claude"
    assert result["cost"] == 0.0
    assert result["usage"] == {"input_tokens": 0, "output_tokens": 0}

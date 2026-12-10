from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from npcpy.gen import response as response_module
from npcpy.gen.response import get_litellm_response, get_ollama_response


TOOLS = [{"type": "function", "function": {
    "name": "lookup", "description": "Look something up",
    "parameters": {"type": "object", "properties": {}},
}}]


def _history():
    return [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_old", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "call_old", "content": "OLD-RESULT"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
    ]


def _check_summary_call(messages):
    contents = [m["content"] for m in messages]
    executed = [c for c in contents if c.startswith("I executed the requested tools.")]
    assert len(executed) == 1
    assert "NEW-RESULT" in executed[0]
    assert "OLD-RESULT" not in executed[0]
    # the earlier result stays where it happened, before the earlier answer
    assert contents.index("OLD-RESULT") < contents.index("first answer")


def test_ollama_summary_only_reports_the_current_turn(monkeypatch):
    monkeypatch.setattr(response_module, "HAS_OLLAMA", True)
    monkeypatch.setattr(response_module, "ollama", MagicMock())
    chat = response_module.ollama.Client.return_value.chat
    chat.side_effect = [
        {"message": {"content": "", "tool_calls": [{"function": {"name": "lookup", "arguments": {}}}]}},
        {"message": {"content": "done"}},
    ]

    get_ollama_response(
        None, model="llama3.2", messages=_history(), tools=TOOLS,
        tool_map={"lookup": lambda: "NEW-RESULT"}, auto_process_tool_calls=True,
    )

    _check_summary_call(chat.call_args_list[1].kwargs["messages"])


def test_litellm_summary_only_reports_the_current_turn():
    tool_call = SimpleNamespace(
        id="call_new", type="function",
        function=SimpleNamespace(name="lookup", arguments="{}"),
    )
    responses = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))], usage=None),
    ]

    with patch("npcpy.gen.response.completion", side_effect=responses) as mocked:
        get_litellm_response(
            prompt=None, model="gpt-test", provider="openai", messages=_history(), tools=TOOLS,
            tool_map={"lookup": lambda: "NEW-RESULT"}, api_key="sk-test", auto_process_tool_calls=True,
        )

    _check_summary_call(mocked.call_args_list[1].kwargs["messages"])

import json
from types import SimpleNamespace
from unittest.mock import patch

from npcpy.gen.response import get_litellm_response


TOOLS = [{
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two numbers",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        },
    },
}]


def _message_response(content=None, refusal=None, tool_calls=None):
    message = SimpleNamespace(content=content, refusal=refusal, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def _tool_call_response():
    tool_call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name="add", arguments=json.dumps({"a": 1, "b": 2})),
    )
    return _message_response(content=None, refusal=None, tool_calls=[tool_call])


def test_direct_response_falls_back_to_refusal_when_content_is_none():
    resp = _message_response(content=None, refusal="I cannot assist with that request.")
    with patch("npcpy.gen.response.completion", return_value=resp):
        result = get_litellm_response(
            prompt="hello",
            model="gpt-test",
            provider="openai",
            api_key="sk-test",
        )

    assert result["response"] == "I cannot assist with that request."
    assert result["messages"][-1]["content"] == "I cannot assist with that request."


def test_direct_response_falls_back_to_refusal_when_content_is_empty():
    resp = _message_response(content="", refusal="Refused due to policy.")
    with patch("npcpy.gen.response.completion", return_value=resp):
        result = get_litellm_response(
            prompt="hello",
            model="gpt-test",
            provider="openai",
            api_key="sk-test",
        )

    assert result["response"] == "Refused due to policy."
    assert result["messages"][-1]["content"] == "Refused due to policy."


def test_direct_response_prefers_content_over_refusal():
    resp = _message_response(content="Normal answer", refusal="Ignored refusal")
    with patch("npcpy.gen.response.completion", return_value=resp):
        result = get_litellm_response(
            prompt="hello",
            model="gpt-test",
            provider="openai",
            api_key="sk-test",
        )

    assert result["response"] == "Normal answer"


def test_direct_response_keeps_none_when_no_refusal():
    resp = _message_response(content=None, refusal=None)
    with patch("npcpy.gen.response.completion", return_value=resp):
        result = get_litellm_response(
            prompt="hello",
            model="gpt-test",
            provider="openai",
            api_key="sk-test",
        )

    assert result["response"] is None


def test_auto_tool_no_calls_falls_back_to_refusal():
    resp = _message_response(content=None, refusal="Cannot run tool for this request.")
    with patch("npcpy.gen.response.completion", return_value=resp):
        result = get_litellm_response(
            prompt="add 1 and 2",
            model="gpt-test",
            provider="openai",
            tools=TOOLS,
            tool_map={"add": lambda a, b: a + b},
            api_key="sk-test",
            auto_process_tool_calls=True,
        )

    assert result["response"] == "Cannot run tool for this request."
    assert result["messages"][-1]["content"] == "Cannot run tool for this request."


def test_auto_tool_summary_completion_falls_back_to_refusal():
    responses = [
        _tool_call_response(),
        _message_response(content=None, refusal="Cannot summarize this output."),
    ]
    with patch("npcpy.gen.response.completion", side_effect=responses) as mocked:
        result = get_litellm_response(
            prompt="add 1 and 2",
            model="gpt-test",
            provider="openai",
            tools=TOOLS,
            tool_map={"add": lambda a, b: a + b},
            api_key="sk-test",
            auto_process_tool_calls=True,
        )

    assert mocked.call_count == 2
    assert result["response"] == "Cannot summarize this output."
    assert result["messages"][-1]["content"] == "Cannot summarize this output."

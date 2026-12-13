import pytest

from npcpy.gen.response import process_tool_calls


@pytest.mark.parametrize("arguments", ["", "  "])
def test_tool_without_parameters_runs_with_empty_arguments(arguments):
    response = {
        "messages": [{"role": "user", "content": "what time is it?"}],
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_time", "arguments": arguments},
            },
        ],
    }

    result = process_tool_calls(
        response, {"get_time": lambda: "12:00"}, "model", "openai", response["messages"]
    )

    assert result["tool_results"][0]["arguments"] == {}
    assert result["tool_results"][0]["result"] == "12:00"

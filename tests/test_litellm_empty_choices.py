from types import SimpleNamespace
from unittest.mock import patch

from npcpy.gen.response import get_litellm_response


def test_direct_response_handles_empty_choices():
    resp = SimpleNamespace(choices=[], usage=None)
    with patch("npcpy.gen.response.completion", return_value=resp):
        result = get_litellm_response(
            prompt="hello",
            model="gpt-test",
            provider="openai",
            api_key="sk-test",
        )

    assert result["response"] == "No response from model"
    assert result["raw_response"] is resp
    assert len(result["messages"]) == 1
    assert result["messages"][0]["role"] == "user"


def test_direct_response_handles_none_choices():
    resp = SimpleNamespace(choices=None, usage=None)
    with patch("npcpy.gen.response.completion", return_value=resp):
        result = get_litellm_response(
            prompt="hello",
            model="gpt-test",
            provider="openai",
            api_key="sk-test",
        )

    assert result["response"] == "No response from model"
    assert result["raw_response"] is resp


def test_direct_response_empty_choices_preserves_usage():
    usage = SimpleNamespace(prompt_tokens=12, completion_tokens=0)
    resp = SimpleNamespace(choices=[], usage=usage)
    with patch("npcpy.gen.response.completion", return_value=resp):
        result = get_litellm_response(
            prompt="hello",
            model="gpt-test",
            provider="openai",
            api_key="sk-test",
        )

    assert result["response"] == "No response from model"
    assert result["usage"] == {"input_tokens": 12, "output_tokens": 0}

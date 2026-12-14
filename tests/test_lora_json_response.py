from unittest.mock import patch

import pytest

from npcpy.gen.response import get_litellm_response


@pytest.mark.parametrize(
    "parsed_response",
    [
        {"answer": 42},
        [1, 2, 3],
        42,
    ],
)
def test_lora_provider_handles_parsed_json_response(parsed_response):
    mock_result = {
        "response": parsed_response,
        "raw_response": str(parsed_response),
        "messages": [{"role": "assistant", "content": str(parsed_response)}],
    }

    with patch("npcpy.gen.response.get_lora_response", return_value=mock_result) as mock_lora:
        result = get_litellm_response(
            prompt="Return JSON",
            model="my-lora-adapter",
            provider="lora",
            format="json",
        )

    mock_lora.assert_called_once()
    assert result["response"] == parsed_response


def test_lora_provider_handles_string_and_empty_response():
    for resp in ("plain text response", "", None):
        mock_result = {"response": resp, "messages": []}
        with patch("npcpy.gen.response.get_lora_response", return_value=mock_result):
            result = get_litellm_response(
                prompt="Hello",
                model="my-lora-adapter",
                provider="lora",
            )
        assert result["response"] == resp

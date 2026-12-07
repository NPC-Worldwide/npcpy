from npcpy.gen.response import _parse_response_format


def test_json_format_strips_think_block_before_parsing():
    result = {}
    _parse_response_format(
        result, '<think>try {a} first</think>{"x":1}', "json"
    )
    assert result["response"] == {"x": 1}
    assert "error" not in result


def test_json_format_without_think_unchanged():
    result = {}
    _parse_response_format(result, '{"x": 1}', "json")
    assert result["response"] == {"x": 1}

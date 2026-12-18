from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

from npcpy.streaming import parse_stream_chunk


def _chunk(**delta):
    return ModelResponseStream(choices=[StreamingChoices(delta=Delta(**delta))])


def test_refusal_delta_is_returned_as_content():
    content, reasoning, tool_calls = parse_stream_chunk(
        _chunk(refusal="I can't help with that."), "gpt-4o-mini", "openai"
    )

    assert content == "I can't help with that."
    assert reasoning == ""
    assert tool_calls == []


def test_content_delta_is_unchanged():
    content, _, _ = parse_stream_chunk(_chunk(content="hello"), "gpt-4o-mini", "openai")

    assert content == "hello"

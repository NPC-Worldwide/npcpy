"""clean_messages_for_llm must not leave assistant messages that providers reject."""

from npcpy.streaming import clean_messages_for_llm

USER = {"role": "user", "content": "What's the weather?"}


def _assistant(content, call_id="a"):
    call = {"id": call_id, "type": "function", "function": {"name": "weather", "arguments": "{}"}}
    return {"role": "assistant", "content": content, "tool_calls": [call]}


def test_message_with_only_orphaned_tool_calls_is_removed():
    for content in (None, ""):
        assert clean_messages_for_llm([USER, _assistant(content), USER]) == [USER, USER]


def test_text_next_to_orphaned_tool_calls_is_kept():
    assert clean_messages_for_llm([USER, _assistant("Let me check.")]) == [
        USER, {"role": "assistant", "content": "Let me check."},
    ]


def test_answered_tool_calls_are_kept():
    messages = [USER, _assistant(None), {"role": "tool", "tool_call_id": "a", "content": "sunny"}]
    assert clean_messages_for_llm(messages) == messages

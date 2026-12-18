"""The stream printers must accept the usage events and None reasoning of LiteLLM streams."""

from types import SimpleNamespace as NS

import pytest

from npcpy.npc_sysenv import (
    print_and_process_stream,
    print_and_process_stream_with_markdown,
)


def _chunk(content, **delta):
    return NS(choices=[NS(delta=NS(content=content, **delta))])


@pytest.mark.parametrize(
    "printer", [print_and_process_stream, print_and_process_stream_with_markdown]
)
def test_stream_printer_skips_usage_dict_chunk(printer):
    chunks = [
        _chunk("Hello "),
        _chunk("world"),
        {"type": "usage", "input_tokens": 3, "output_tokens": 2},
    ]

    output = printer(iter(chunks), "gpt-4o-mini", "openai")

    assert output.endswith("Hello world")


@pytest.mark.parametrize(
    "printer", [print_and_process_stream, print_and_process_stream_with_markdown]
)
def test_stream_printer_accepts_none_reasoning_content(printer):
    chunks = [
        _chunk("Hello ", reasoning_content=None),
        _chunk("world", reasoning_content=None),
    ]

    output = printer(iter(chunks), "gpt-4o-mini", "openai")

    assert output.endswith("Hello world")

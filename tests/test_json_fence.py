import json

import pytest


@pytest.mark.parametrize(
    "reply",
    [
        '```json\n{"a": 1}\n```',
        '```json{"a": 1}```',
        '```\n{"a": 1}\n```',
        '  ```json\r\n{"a": 1}\r\n```  ',
        '{"a": 1}',
    ],
)
def test_outer_fence_is_removed(reply):
    from npcpy.gen.response import _strip_json_fence

    assert json.loads(_strip_json_fence(reply)) == {"a": 1}


def test_backticks_inside_a_json_string_are_kept():
    from npcpy.gen.response import _strip_json_fence

    code = "```python\nprint('hi')\n```"
    reply = "```json\n" + json.dumps({"code": code, "n": 2}) + "\n```"

    assert json.loads(_strip_json_fence(reply)) == {"code": code, "n": 2}


def test_jinx_inputs_keep_a_code_fence_inside_a_value(monkeypatch):
    from types import SimpleNamespace

    from npcpy import llm_funcs

    code = "```python\nprint('hi')\n```"
    reply = "```json\n" + json.dumps({"code": code}) + "\n```"
    jinx = SimpleNamespace(jinx_name="run_code", inputs=["code"], to_dict=lambda: {})
    seen = {}

    monkeypatch.setattr(llm_funcs, "get_llm_response", lambda *a, **k: {"response": reply})

    def fake_execute(jinx_arg, input_values, *args, **kwargs):
        seen.update(input_values)
        return {"output": "ok"}

    monkeypatch.setattr(llm_funcs, "_execute_jinx", fake_execute)

    llm_funcs.handle_jinx_call("run it", "run_code", {"run_code": jinx}, n_attempts=0)

    assert seen["code"] == code

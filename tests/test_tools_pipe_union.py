"""auto_tools must treat ``X | None`` the same as ``Optional[X]``."""

from typing import List, Optional

from npcpy.tools import auto_tools, python_type_to_json_schema


def test_pipe_union_matches_optional():
    assert python_type_to_json_schema(int | None) == python_type_to_json_schema(Optional[int])
    assert python_type_to_json_schema(None | bool) == {"type": "boolean"}
    assert python_type_to_json_schema(list[str] | None) == python_type_to_json_schema(Optional[List[str]])


def test_auto_tools_schema_for_pipe_union_parameters():
    def search(query: str, top_k: int | None = None, tags: list[str] | None = None,
               exact: bool | None = None, score: float | None = None):
        """Search the index."""

    schema, _ = auto_tools([search])
    props = schema[0]["function"]["parameters"]["properties"]

    assert props["top_k"]["type"] == "integer"
    assert props["tags"]["type"] == "array"
    assert props["tags"]["items"] == {"type": "string"}
    assert props["exact"]["type"] == "boolean"
    assert props["score"]["type"] == "number"
    assert schema[0]["function"]["parameters"]["required"] == ["query"]

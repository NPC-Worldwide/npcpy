"""auto_tools must tell the model which values a ``Literal`` parameter takes."""

from typing import List, Literal, Optional

from npcpy.tools import auto_tools


def test_literal_parameters_list_their_values():
    def sort(items: List[Literal["name", "date"]], order: Literal["asc", "desc"] = "asc",
             level: Optional[Literal[1, 2, 3]] = None, limit: Literal["all", 10] = "all"):
        """Sort the items."""

    schema, _ = auto_tools([sort])
    props = schema[0]["function"]["parameters"]["properties"]

    assert props["items"]["items"] == {"type": "string", "enum": ["name", "date"]}
    assert (props["order"]["type"], props["order"]["enum"]) == ("string", ["asc", "desc"])
    assert (props["level"]["type"], props["level"]["enum"]) == ("integer", [1, 2, 3])
    assert props["limit"]["enum"] == ["all", 10]
    assert "type" not in props["limit"]

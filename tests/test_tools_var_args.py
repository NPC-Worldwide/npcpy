"""auto_tools must not offer ``*args`` and ``**kwargs`` as parameters of a tool."""

from npcpy.tools import auto_tools


def test_var_args_are_not_parameters():
    def search(query: str, *tags: str, limit: int = 5, **options):
        """Search the index."""
        return query, tags, limit, options

    schema, tool_map = auto_tools([search])
    parameters = schema[0]["function"]["parameters"]

    assert list(parameters["properties"]) == ["query", "limit"]
    assert parameters["required"] == ["query"]
    assert tool_map["search"](**{"query": "npc"}) == ("npc", (), 5, {})

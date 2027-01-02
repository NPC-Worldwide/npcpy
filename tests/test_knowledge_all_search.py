"""/api/knowledge/all_search covers edited and unedited memories."""

import pytest
import yaml

from npcpy import serve
from npcpy.memory.knowledge_store import KnowledgeStore


@pytest.fixture
def client(tmp_path, monkeypatch):
    store = KnowledgeStore(str(tmp_path))
    store.append_memory(mem_id="edited", initial_memory="Billing runs on Stripe")
    store.update_memory("edited", "human-edited", final_memory="Billing runs on Paddle")
    # final_memory stays None until someone edits the memory
    store.append_memory(mem_id="pending", initial_memory="Login runs on Clerk")

    registry = tmp_path / "registry.yaml"
    registry.write_text(yaml.safe_dump({"stores": [store.directory]}), encoding="utf-8")
    monkeypatch.setitem(serve.app.config, "KG_REGISTRY_PATH", str(registry))
    return serve.app.test_client()


@pytest.mark.parametrize("query, expected", [
    ("paddle", ["edited"]),
    ("STRIPE", ["edited"]),
    ("clerk", ["pending"]),
    ("runs on", ["edited", "pending"]),
    ("auth0", []),
])
def test_all_search(client, query, expected):
    resp = client.get("/api/knowledge/all_search", query_string={"q": query})

    assert resp.status_code == 200, resp.get_json()
    assert [m["id"] for m in resp.get_json()["memories"]] == expected

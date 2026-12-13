"""The /api/kg node, edge and rollback routes edit .knowledge.yaml stores."""

import pytest

from npcpy import serve
from npcpy.memory.knowledge_store import KnowledgeStore


@pytest.fixture
def client():
    serve.app.config["TESTING"] = True
    return serve.app.test_client()


@pytest.fixture
def store_dir(tmp_path):
    return str(tmp_path)


def _data(store_dir):
    return KnowledgeStore(store_dir).load()


def test_add_concept_node(client, store_dir):
    resp = client.post(
        "/api/kg/node",
        json={
            "id": "alpha",
            "type": "concept",
            "properties": {"description": "first"},
            "storePaths": [store_dir],
        },
    )

    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["added_to"] == 1
    concepts = _data(store_dir)["concepts"]
    assert [(c["name"], c["description"]) for c in concepts] == [("alpha", "first")]
    assert concepts[0]["id"] and concepts[0]["created_at"]


def test_add_fact_node(client, store_dir):
    resp = client.post(
        "/api/kg/node",
        json={"id": "water boils", "type": "fact", "storePaths": [store_dir]},
    )

    assert resp.status_code == 200, resp.get_json()
    memories = _data(store_dir)["memories"]
    assert [m["final_memory"] for m in memories] == ["water boils"]


def test_update_and_delete_node(client, store_dir):
    client.post(
        "/api/kg/node",
        json={"id": "alpha", "properties": {"description": "old"}, "storePaths": [store_dir]},
    )

    resp = client.put(
        "/api/kg/node/alpha",
        json={"properties": {"description": "new"}, "storePaths": [store_dir]},
    )
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["updated"] == 1
    assert _data(store_dir)["concepts"][0]["description"] == "new"

    resp = client.delete("/api/kg/node/alpha", json={"storePaths": [store_dir]})
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["removed"] == 1
    assert _data(store_dir)["concepts"] == []


def test_add_and_delete_edge(client, store_dir):
    body = {"source": "a", "target": "b", "type": "causes", "storePaths": [store_dir]}

    resp = client.post("/api/kg/edge", json=body)
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["added_to"] == 1
    # A second identical edge is not added again.
    assert client.post("/api/kg/edge", json=body).get_json()["added_to"] == 0
    links = _data(store_dir)["links"]
    assert [(l["from"], l["to"], l["relation"]) for l in links] == [("a", "b", "causes")]

    resp = client.delete("/api/kg/edge/a/b", json={"storePaths": [store_dir]})
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["removed"] == 1
    assert _data(store_dir)["links"] == []


def test_rollback_clears_concepts_and_links_but_keeps_memories(client, store_dir):
    client.post("/api/kg/node", json={"id": "alpha", "storePaths": [store_dir]})
    client.post("/api/kg/node", json={"id": "a fact", "type": "fact", "storePaths": [store_dir]})
    client.post("/api/kg/edge", json={"source": "x", "target": "y", "storePaths": [store_dir]})

    resp = client.post("/api/kg/rollback", json={"storePaths": [store_dir]})

    assert resp.status_code == 200, resp.get_json()
    data = _data(store_dir)
    assert data["concepts"] == []
    assert data["links"] == []
    assert [m["final_memory"] for m in data["memories"]] == ["a fact"]


def test_trigger_and_ingest_reach_the_store(client, store_dir, monkeypatch):
    calls = []

    def fake_sleep(self, model=None, provider=None, **kw):
        calls.append(("sleep", self.directory, model, provider))
        return {"concepts_added": 2, "links_added": 1}

    def fake_create(self, model=None, provider=None, context="", content_text=None, **kw):
        calls.append(("create", self.directory, content_text))
        return {"facts": 3, "concepts": 4}

    monkeypatch.setattr(KnowledgeStore, "sleep", fake_sleep)
    monkeypatch.setattr(KnowledgeStore, "create", fake_create)

    resp = client.post(
        "/api/kg/trigger",
        json={"process_type": "sleep", "model": "m", "provider": "p", "storePaths": [store_dir]},
    )
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["changes"] == {"concepts_added": 2, "links_added": 1}

    resp = client.post(
        "/api/kg/ingest", json={"content": "some text", "storePaths": [store_dir]}
    )
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json() == {"success": True, "facts": 3, "concepts": 4}
    assert [c[0] for c in calls] == ["sleep", "create"]
    assert calls[1][2] == "some text"


@pytest.mark.parametrize(
    "method, url, body",
    [
        ("post", "/api/kg/node", {"id": "n"}),
        ("put", "/api/kg/node/n", {}),
        ("delete", "/api/kg/node/n", {}),
        ("post", "/api/kg/edge", {"source": "a", "target": "b"}),
        ("delete", "/api/kg/edge/a/b", {}),
        ("post", "/api/kg/trigger", {}),
        ("post", "/api/kg/ingest", {"content": "x"}),
        ("post", "/api/kg/rollback", {}),
    ],
)
def test_routes_require_store_paths(client, method, url, body):
    resp = getattr(client, method)(url, json=body)

    assert resp.status_code == 400
    assert "storePaths" in resp.get_json()["error"]

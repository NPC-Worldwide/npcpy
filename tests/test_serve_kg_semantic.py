"""Semantic KG search/embed endpoints must work without extra configuration."""

import sys
import types

import pandas as pd
import pytest


class _FakeCollection:
    def __init__(self):
        self.docs = {}

    def get(self, ids):
        return {"ids": [i for i in ids if i in self.docs]}

    def add(self, documents, embeddings, metadatas, ids):
        for doc, meta, id_ in zip(documents, metadatas, ids):
            self.docs[id_] = (doc, meta)

    def query(self, query_embeddings, n_results, where=None):
        items = list(self.docs.items())[:n_results]
        return {
            "documents": [[d for _, (d, _) in items]],
            "metadatas": [[m for _, (_, m) in items]],
            "ids": [[i for i, _ in items]],
            "distances": [[0.0 for _ in items]],
        }


@pytest.fixture
def client(tmp_path, monkeypatch):
    collections = {}
    paths = []

    class _FakeClient:
        def __init__(self, path):
            paths.append(path)

        def get_or_create_collection(self, name):
            return collections.setdefault(name, _FakeCollection())

    monkeypatch.setitem(
        sys.modules, "chromadb", types.SimpleNamespace(PersistentClient=_FakeClient)
    )

    import npcpy.serve as serve

    monkeypatch.setattr(
        serve, "get_embeddings", lambda texts, *a, **k: [[0.1, 0.2] for _ in texts]
    )
    facts = pd.DataFrame(
        [{"statement": "the sky is blue", "generation": 0, "origin": "t", "type": "f"}]
    )
    monkeypatch.setattr(serve, "load_kg_data", lambda *a, **k: (None, facts, None))
    monkeypatch.setitem(serve.app.config, "DATA_DIR", str(tmp_path))
    monkeypatch.delitem(serve.app.config, "CHROMA_DB_PATH", raising=False)
    serve.app.config["TESTING"] = True
    with serve.app.test_client() as c:
        c.chroma_paths = paths
        yield c


def test_embed_then_semantic_search(client, tmp_path):
    resp = client.post("/api/kg/embed", json={})
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["embedded"] == 1

    resp = client.get("/api/kg/search/semantic?q=sky")
    assert resp.status_code == 200, resp.get_json()
    data = resp.get_json()
    assert [f["statement"] for f in data["facts"]] == ["the sky is blue"]
    assert all(p.startswith(str(tmp_path)) for p in client.chroma_paths)

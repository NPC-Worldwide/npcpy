"""Tests for POST /api/kg/population seeding from knowledge stores."""

import pytest

from npcpy import serve
from npcpy.memory.knowledge_store import KnowledgeStore


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(serve.app.config, "TESTING", True)
    monkeypatch.setitem(serve.app.config, "DB_PATH", str(tmp_path / "npcpy.db"))
    return serve.app.test_client()


def test_create_kg_population_default_seed_empty_store(client, tmp_path):
    resp = client.post(
        "/api/kg/population",
        json={
            "name": "empty_seed_pop",
            "population_size": 2,
            "model": "llama3.2",
            "provider": "ollama",
            "storePaths": [str(tmp_path)],
        },
    )

    assert resp.status_code == 200, resp.get_json()
    body = resp.get_json()
    assert body["success"] is True
    assert body["id"] == "empty_seed_pop"

    get_resp = client.get("/api/kg/population/empty_seed_pop")
    assert get_resp.status_code == 200, get_resp.get_json()
    individuals = get_resp.get_json()["individuals"]
    assert len(individuals) == 2
    assert all(ind["facts"] == 0 and ind["concepts"] == 0 for ind in individuals)


def test_create_kg_population_seeds_from_store_paths(client, tmp_path):
    store = KnowledgeStore(str(tmp_path))
    store.save(
        {
            "concepts": [{"name": "physics", "description": "natural science"}],
            "memories": [{"id": "m1", "final_memory": "water boils at 100C"}],
            "links": [
                {"from": "physics", "to": "chemistry", "type": "concept_to_concept"},
                {"from": "water boils at 100C", "to": "physics", "type": "fact_to_concept"},
                {"from": "water boils at 100C", "to": "thermodynamics", "type": "memory_to_concept"},
                {"from": "water boils at 100C", "to": "ice melts at 0C", "type": "memory_to_memory"},
            ],
        }
    )

    resp = client.post(
        "/api/kg/population",
        json={
            "name": "seeded_pop",
            "population_size": 2,
            "model": "llama3.2",
            "provider": "ollama",
            "seed_from_kg": True,
            "storePaths": [str(tmp_path)],
        },
    )

    assert resp.status_code == 200, resp.get_json()

    get_resp = client.get("/api/kg/population/seeded_pop")
    assert get_resp.status_code == 200, get_resp.get_json()
    individuals = get_resp.get_json()["individuals"]
    assert len(individuals) == 2
    assert all(ind["facts"] == 1 and ind["concepts"] == 1 for ind in individuals)

    ind_id = individuals[0]["individual_id"]
    ind_resp = client.get(f"/api/kg/population/seeded_pop/individual/{ind_id}")
    assert ind_resp.status_code == 200, ind_resp.get_json()
    kg_data = ind_resp.get_json()["kg_data"]
    assert kg_data["facts"] == [{"statement": "water boils at 100C"}]
    assert kg_data["concepts"] == [{"name": "physics"}]
    assert kg_data["concept_links"] == [["physics", "chemistry"]]
    assert kg_data["fact_to_concept_links"] == {"water boils at 100C": ["physics", "thermodynamics"]}
    assert kg_data["fact_to_fact_links"] == [["water boils at 100C", "ice melts at 0C"]]


def test_create_kg_population_without_seed(client, tmp_path):
    store = KnowledgeStore(str(tmp_path))
    store.save(
        {
            "concepts": [{"name": "physics"}],
            "memories": [{"id": "m1", "final_memory": "water boils at 100C"}],
            "links": [],
        }
    )

    resp = client.post(
        "/api/kg/population",
        json={
            "name": "unseeded_pop",
            "population_size": 2,
            "model": "llama3.2",
            "provider": "ollama",
            "seed_from_kg": False,
            "storePaths": [str(tmp_path)],
        },
    )

    assert resp.status_code == 200, resp.get_json()
    get_resp = client.get("/api/kg/population/unseeded_pop")
    assert get_resp.status_code == 200, get_resp.get_json()
    individuals = get_resp.get_json()["individuals"]
    assert len(individuals) == 2
    assert all(ind["facts"] == 0 and ind["concepts"] == 0 for ind in individuals)

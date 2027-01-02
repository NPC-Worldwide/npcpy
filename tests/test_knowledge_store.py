"""KnowledgeStore keeps saved memories when several writers use one .knowledge.yaml."""

import threading

import pytest

from npcpy.memory import knowledge_graph, knowledge_store
from npcpy.memory.knowledge_store import KnowledgeStore

NOTES = "The project moved its billing from Stripe to Paddle in March, after the audit.\n"


@pytest.fixture
def store(tmp_path):
    (tmp_path / "notes.txt").write_text(NOTES, encoding="utf-8")
    store = KnowledgeStore(str(tmp_path))
    store.append_memory(mem_id="old", initial_memory="Existing memory")
    return store


def _write_during_model_call(store):
    """What a user can do from another request while the model is running."""
    other = KnowledgeStore(store.directory)
    other.append_memory(mem_id="new", initial_memory="Added meanwhile")
    other.update_memory("old", "human-approved")


def _statuses(store):
    return {m["id"]: m["status"] for m in store.get_memories()}


def test_search_finds_edits_and_original_text_once(tmp_path):
    store = KnowledgeStore(str(tmp_path))
    mem_id = store.append_memory(initial_memory="Billing uses Stripe")
    store.update_memory(mem_id, "human-approved", final_memory="Billing uses Paddle")

    memory = store.get_memories()[0]
    assert store.search_memories("paddle") == [memory]
    assert store.search_memories("stripe") == [memory]
    assert store.search_memories("billing") == [memory]


def test_extraction_keeps_changes_made_during_the_model_call(store, monkeypatch):
    def fake_get_facts(text, **kwargs):
        _write_during_model_call(store)
        return [{"statement": "Billing uses Paddle"}]

    monkeypatch.setattr(knowledge_store, "get_facts", fake_get_facts)

    stats = store.extract_from_directory()

    assert stats["new_memories"] == 1
    memories = store.get_memories()
    assert [m["initial_memory"] for m in memories] == [
        "Existing memory",
        "Added meanwhile",
        "Billing uses Paddle",
    ]
    assert _statuses(store)["old"] == "human-approved"
    assert store.extract_from_directory()["files_skipped"] == 1


def test_overlapping_extractions_add_a_file_once(store, monkeypatch):
    calls = []

    def fake_get_facts(text, **kwargs):
        calls.append(text)
        if len(calls) == 1:
            KnowledgeStore(store.directory).extract_from_directory()
        return [{"statement": "Billing uses Paddle"}]

    monkeypatch.setattr(knowledge_store, "get_facts", fake_get_facts)

    stats = store.extract_from_directory()

    assert len(calls) == 2
    assert stats["new_memories"] == 0
    statements = [m["initial_memory"] for m in store.get_memories()]
    assert statements == ["Existing memory", "Billing uses Paddle"]


@pytest.mark.parametrize("absolute", [False, True])
def test_extraction_keeps_custom_stores_and_scan_history_separate(tmp_path, monkeypatch, absolute):
    child = tmp_path / "child"
    child.mkdir()
    for folder in (tmp_path, child):
        (folder / "notes.txt").write_text(NOTES, encoding="utf-8")

    monkeypatch.setattr(knowledge_store, "get_facts", lambda text, **kw: [{"statement": text}])
    default = KnowledgeStore(str(tmp_path))
    assert default.extract_from_directory()["new_memories"] == 2

    filename = str(tmp_path / "project.yaml") if absolute else "project.yaml"
    custom = KnowledgeStore(str(tmp_path), filename=filename)
    assert custom.extract_from_directory()["new_memories"] == 2
    assert custom.extract_from_directory()["files_skipped"] == 2
    for folder in (tmp_path, child):
        data = KnowledgeStore(str(folder), filename="project.yaml").load()
        assert list(data["scanned_files"]) == ["notes.txt"]
        assert [m["source_id"] for m in data["memories"]] == ["notes.txt"]
        assert len(KnowledgeStore(str(folder)).get_memories()) == 1


def test_evolve_uses_the_configured_store_for_new_facts(tmp_path, monkeypatch):
    (tmp_path / "notes.txt").write_text(NOTES, encoding="utf-8")
    store = KnowledgeStore(str(tmp_path), filename="project.yaml")

    def fake_evolve(existing_kg, new_facts, **kwargs):
        assert [f["statement"] for f in new_facts] == ["Billing uses Paddle"]
        return existing_kg, {}

    monkeypatch.setattr(knowledge_store, "get_facts", lambda text, **kw: [{"statement": "Billing uses Paddle"}])
    monkeypatch.setattr(knowledge_graph, "kg_evolve_incremental", fake_evolve)
    assert store.evolve()["status"] == "success"
    assert not (tmp_path / ".knowledge.yaml").exists()


@pytest.mark.parametrize("full_rebuild", [False, True])
def test_evolve_keeps_changes_made_during_the_model_call(store, monkeypatch, full_rebuild):
    store.add_concept("Old concept")

    def fake_evolve(existing_kg, **kwargs):
        _write_during_model_call(store)
        return {
            "generation": 1,
            "concepts": [{"name": "Billing", "description": "Payments"}],
            "fact_to_concept_links": {"Existing memory": ["Billing"]},
        }, {}

    monkeypatch.setattr(knowledge_store, "get_facts", lambda text, **kwargs: [])
    monkeypatch.setattr(knowledge_graph, "kg_evolve_incremental", fake_evolve)

    result = store.evolve(full_rebuild=full_rebuild)

    assert _statuses(store) == {"old": "human-approved", "new": "pending_approval"}
    data = store.load()
    kept = [] if full_rebuild else ["Old concept"]
    assert [c["name"] for c in data["concepts"]] == kept + ["Billing"]
    billing = data["concepts"][-1]
    assert billing["memory_ids"] == ["old"]
    assert [(link["from"], link["to"]) for link in data["links"]] == [("old", billing["id"])]
    assert result["status"] == "success"
    assert result["concepts_added"] == len(data["concepts"])
    assert result["links_added"] == 1
    assert result["last_evolved_at"] == data["last_evolved_at"]


@pytest.mark.parametrize(
    "damage",
    [
        lambda text: "<<<<<<< HEAD\n" + text,
        lambda text: "- not\n- a mapping\n",
    ],
    ids=["conflict-marker", "not-a-mapping"],
)
def test_unreadable_file_is_not_overwritten(store, tmp_path, damage):
    path = tmp_path / ".knowledge.yaml"
    path.write_text(damage(path.read_text(encoding="utf-8")), encoding="utf-8")
    before = path.read_bytes()

    with pytest.raises(Exception, match="knowledge.yaml"):
        store.append_memory(initial_memory="One more")

    assert path.read_bytes() == before


def test_empty_file_is_an_empty_store(tmp_path):
    (tmp_path / ".knowledge.yaml").write_text("", encoding="utf-8")
    store = KnowledgeStore(str(tmp_path))

    store.append_memory(mem_id="first", initial_memory="First memory")

    assert [m["id"] for m in store.get_memories()] == ["first"]


def test_parallel_appends_from_separate_stores_are_all_kept(tmp_path):
    count = 20
    barrier = threading.Barrier(count)
    errors = []

    def append(i):
        store = KnowledgeStore(str(tmp_path))
        barrier.wait()
        try:
            store.append_memory(mem_id=str(i), initial_memory=f"Memory {i}")
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=append, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    ids = {m["id"] for m in KnowledgeStore(str(tmp_path)).get_memories()}
    assert ids == {str(i) for i in range(count)}

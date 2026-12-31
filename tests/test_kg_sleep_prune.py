import pytest

from npcpy.memory import knowledge_graph
from npcpy.memory.knowledge_graph import (
    kg_explore_concept,
    kg_get_facts_for_concept,
    kg_link_search,
    kg_sleep_process,
)

PRUNED = "Python was first released in 1991"
KEPT = "The first Python release came out in 1991"
OTHER = "Guido van Rossum created Python"


def _graph():
    statements = [PRUNED, KEPT, OTHER] + [f"Filler fact {i}" for i in range(9)]
    return {
        "generation": 1,
        "facts": [{"statement": s, "generation": 0} for s in statements],
        "concepts": [{"name": "Python"}, {"name": "Filler"}],
        "concept_links": [("Filler", "Python")],
        "fact_to_concept_links": {
            s: ["Filler" if s.startswith("Filler") else "Python"] for s in statements
        },
        "fact_to_fact_links": [(PRUNED, KEPT), (OTHER, PRUNED), (KEPT, OTHER)],
    }


def _sleep(monkeypatch, decision):
    monkeypatch.setattr(
        knowledge_graph.random,
        "choice",
        lambda facts: next(f for f in facts if f["statement"] == PRUNED),
    )
    monkeypatch.setattr(
        knowledge_graph, "consolidate_facts_llm", lambda *args, **kwargs: {"decision": decision}
    )
    kg, _ = kg_sleep_process(_graph(), operations_config=["prune"])
    return kg


def test_prune_removes_the_links_of_the_fact(monkeypatch):
    kg = _sleep(monkeypatch, "redundant")

    assert PRUNED not in [f["statement"] for f in kg["facts"]]
    assert PRUNED not in kg["fact_to_concept_links"]
    assert [sorted(link) for link in kg["fact_to_fact_links"]] == [sorted((KEPT, OTHER))]
    assert kg["fact_to_concept_links"][KEPT] == ["Python"]
    assert len(kg["fact_to_concept_links"]) == len(kg["facts"])
    assert kg["concept_links"] == [["Filler", "Python"]]


@pytest.mark.parametrize(
    "found",
    [
        lambda kg: kg_get_facts_for_concept(kg, "Python"),
        lambda kg: kg_explore_concept(kg, "Python")["direct_facts"],
        lambda kg: [r["content"] for r in kg_link_search(kg, "Guido")],
    ],
    ids=["facts_for_concept", "explore_concept", "link_search"],
)
def test_searches_do_not_return_a_pruned_fact(monkeypatch, found):
    results = found(_sleep(monkeypatch, "redundant"))

    assert KEPT in results
    assert PRUNED not in results


def test_a_novel_fact_keeps_its_links(monkeypatch):
    kg = _sleep(monkeypatch, "novel")

    assert PRUNED in [f["statement"] for f in kg["facts"]]
    assert kg["fact_to_concept_links"][PRUNED] == ["Python"]
    assert len(kg["fact_to_fact_links"]) == 3

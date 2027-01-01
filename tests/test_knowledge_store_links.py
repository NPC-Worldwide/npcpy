from npcpy.memory.knowledge_store import KnowledgeStore


def test_memory_link_filter_includes_both_link_collections(tmp_path):
    store = KnowledgeStore(str(tmp_path))
    speakers = store.append_memory(initial_memory="Dad built a pair of speakers")
    neighbours = store.append_memory(initial_memory="The neighbours know all our songs")
    home = store.add_concept("Home")
    incoming = store.add_link(neighbours, speakers, "caused_by")
    outgoing = store.add_link(speakers, home, "belongs_to", "memory_to_concept")
    manual = store.append_link(speakers, neighbours, "precedes")
    store.add_link(neighbours, home, "belongs_to", "memory_to_concept")

    links = KnowledgeStore(str(tmp_path)).get_links_for_memory(speakers)

    assert [link["id"] for link in links["incoming"]] == [incoming]
    assert [link["id"] for link in links["outgoing"]] == [outgoing, manual]

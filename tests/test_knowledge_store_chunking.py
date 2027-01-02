import pytest

from npcpy.memory import knowledge_store


@pytest.mark.parametrize(
    ("length", "expected_sizes"),
    [
        (100_000, [100_000]),
        (100_001, [100_000, 1]),
        (198_000, [100_000, 98_000]),
        (200_000, [100_000, 100_000]),
        (250_000, [100_000, 100_000, 50_000]),
    ],
)
def test_extract_from_directory_reads_trailing_chunk(
    tmp_path, monkeypatch, length, expected_sizes
):
    unit = "project notes entry\n"
    text = (unit * (length // len(unit) + 1))[:length]
    (tmp_path / "notes.txt").write_text(text, encoding="utf-8", newline="\n")

    seen = []

    def fake_get_facts(segment, **kwargs):
        seen.append(segment)
        return [{"statement": f"chunk {len(seen)} len={len(segment)}"}]

    monkeypatch.setattr(knowledge_store, "get_facts", fake_get_facts)
    store = knowledge_store.KnowledgeStore(str(tmp_path))

    stats = store.extract_from_directory()

    assert [len(s) for s in seen] == expected_sizes
    assert "".join(seen) == text
    assert stats["new_memories"] == len(expected_sizes)
    assert store.load()["scanned_files"]["notes.txt"]["facts"] == len(expected_sizes)
    assert store.extract_from_directory()["files_skipped"] == 1

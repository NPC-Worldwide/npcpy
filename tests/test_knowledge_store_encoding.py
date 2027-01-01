import pytest

from npcpy.memory import knowledge_store


@pytest.mark.parametrize(
    ("name", "document"),
    [
        ("notes.csv", "topic,description\nmeeting,{text}\n"),
        ("notes.json", '{{"meeting": "{text}"}}'),
        ("notes.html", "<p>{text}</p>"),
    ],
)
@pytest.mark.parametrize("encoding", ["latin-1", "utf-8"])
def test_extract_documents_with_accented_text(
    tmp_path, monkeypatch, name, document, encoding
):
    text = "The São Paulo team meets at the café every Monday to review the weekly schedule."
    (tmp_path / name).write_bytes(document.format(text=text).encode(encoding))
    seen = []

    def get_facts(content, **kwargs):
        seen.append(content)
        return []

    monkeypatch.setattr(knowledge_store, "get_facts", get_facts)
    store = knowledge_store.KnowledgeStore(str(tmp_path))
    store.extract_from_directory()

    assert store.load()["scanned_files"][name]["decision"] == "extracted"
    assert len(seen) == 1
    assert text in seen[0]
    assert store.extract_from_directory()["files_skipped"] == 1

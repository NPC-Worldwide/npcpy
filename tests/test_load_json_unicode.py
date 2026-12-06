import json

from npcpy.data.load import load_file_contents


def test_load_file_contents_json_keeps_non_ascii(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps({"name": "niño", "city": "東京", "greeting": "café"}, ensure_ascii=False),
        encoding="utf-8",
    )

    chunks = load_file_contents(str(path))
    text = "\n".join(chunks)

    assert "niño" in text
    assert "東京" in text
    assert "café" in text
    assert "\\u" not in text

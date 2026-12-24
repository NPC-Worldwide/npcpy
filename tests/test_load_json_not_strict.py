import pytest

from npcpy.data.load import load_file_contents


@pytest.mark.parametrize(
    "text",
    [
        '{\n  // compiler settings\n  "strict": true,\n}',
        '{"id": 1}\n{"id": 2}',
        '\ufeff{"id": 1}',
    ],
    ids=["comments", "json-lines", "bom"],
)
def test_load_file_contents_keeps_text_of_json_that_does_not_parse(tmp_path, text):
    path = tmp_path / "data.json"
    path.write_text(text, encoding="utf-8")

    assert "".join(load_file_contents(str(path))) == text


def test_load_file_contents_empty_json_has_no_chunks(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("", encoding="utf-8")

    assert load_file_contents(str(path)) == []

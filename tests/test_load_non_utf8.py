import pytest

from npcpy.data.load import (
    load_csv,
    load_file_contents,
    load_html,
    load_json,
    load_txt,
)


def test_load_txt_non_utf8(tmp_path):
    path = tmp_path / "latin1.txt"
    path.write_bytes("café résumé\n".encode("latin-1"))

    assert load_txt(str(path)) == "café résumé\n"


def test_load_csv_non_utf8(tmp_path):
    path = tmp_path / "latin1.csv"
    path.write_bytes("name,city\nJosé,São Paulo\n".encode("latin-1"))

    df = load_csv(str(path))
    assert df.loc[0, "name"] == "José"
    assert df.loc[0, "city"] == "São Paulo"


def test_load_json_non_utf8(tmp_path):
    path = tmp_path / "latin1.json"
    path.write_bytes('{"city": "São Paulo", "drink": "café"}'.encode("latin-1"))

    assert load_json(str(path)) == {"city": "São Paulo", "drink": "café"}


def test_load_html_non_utf8(tmp_path):
    pytest.importorskip("bs4")
    path = tmp_path / "latin1.html"
    path.write_bytes("<html><body><p>café</p></body></html>".encode("latin-1"))

    assert load_html(str(path)) == "café"


@pytest.mark.parametrize(
    ("filename", "payload", "expected"),
    [
        ("note.txt", "café", "café"),
        ("table.csv", "name,city\nJosé,São Paulo\n", "José"),
        ("data.json", '{"city": "São Paulo"}', "São Paulo"),
        ("page.html", "<html><body><p>café</p></body></html>", "café"),
    ],
)
def test_load_file_contents_non_utf8(tmp_path, filename, payload, expected):
    if filename.endswith(".html"):
        pytest.importorskip("bs4")
    path = tmp_path / filename
    path.write_bytes(payload.encode("latin-1"))

    chunks = load_file_contents(str(path))
    joined = "\n".join(chunks)
    assert "Error loading file" not in joined
    assert expected in joined

"""Test suite for data loading functionality."""

import os
import tempfile
import shutil
import pytest
import pandas as pd


class TestLoadCSV:
    """Test CSV file loading."""

    def test_load_csv(self):
        """Test CSV file loading"""
        from npcpy.data.load import load_csv

        temp_dir = tempfile.mkdtemp()
        csv_file = os.path.join(temp_dir, "test.csv")

        try:
            with open(csv_file, "w") as f:
                f.write("name,age,city\n")
                f.write("John,25,NYC\n")
                f.write("Jane,30,LA\n")

            df = load_csv(csv_file)

            assert isinstance(df, pd.DataFrame)
            assert len(df) == 2
            assert "name" in df.columns
            assert df.iloc[0]["name"] == "John"

        finally:
            shutil.rmtree(temp_dir)


class TestLoadJSON:
    """Test JSON file loading."""

    def test_load_json(self):
        """Test JSON file loading"""
        from npcpy.data.load import load_json
        import json

        temp_dir = tempfile.mkdtemp()
        json_file = os.path.join(temp_dir, "test.json")

        try:
            data = [
                {"name": "Alice", "score": 95},
                {"name": "Bob", "score": 87}
            ]
            with open(json_file, "w") as f:
                json.dump(data, f)

            data_out = load_json(json_file)

            assert isinstance(data_out, list)
            assert data_out[0]["name"] == "Alice"

        finally:
            shutil.rmtree(temp_dir)


class TestLoadTxt:
    """Test text file loading."""

    def test_load_txt(self):
        """Test text file loading"""
        from npcpy.data.load import load_txt

        temp_dir = tempfile.mkdtemp()
        txt_file = os.path.join(temp_dir, "test.txt")

        try:
            test_content = "This is a test document.\nIt has multiple lines.\nAnd some content."
            with open(txt_file, "w") as f:
                f.write(test_content)

            text = load_txt(txt_file)

            assert isinstance(text, str)
            assert test_content in text

        finally:
            shutil.rmtree(temp_dir)


class TestLoadFileContents:
    """Test load_file_contents functionality."""

    def test_load_file_contents_txt(self):
        """Test load_file_contents with text file"""
        from npcpy.data.load import load_file_contents

        temp_dir = tempfile.mkdtemp()
        txt_file = os.path.join(temp_dir, "test.txt")

        try:
            content = "This is a test. " * 100
            with open(txt_file, "w") as f:
                f.write(content)

            chunks = load_file_contents(txt_file, chunk_size=100)

            assert isinstance(chunks, list)
            assert len(chunks) > 1
            assert all(isinstance(chunk, str) for chunk in chunks)

        finally:
            shutil.rmtree(temp_dir)

    def test_load_file_contents_csv(self):
        """Test load_file_contents with CSV file"""
        from npcpy.data.load import load_file_contents

        temp_dir = tempfile.mkdtemp()
        csv_file = os.path.join(temp_dir, "test.csv")

        try:
            with open(csv_file, "w") as f:
                f.write("id,name,value\n")
                for i in range(50):
                    f.write(f"{i},item_{i},{i*10}\n")

            chunks = load_file_contents(csv_file, chunk_size=200)

            assert isinstance(chunks, list)
            assert len(chunks) >= 1
            assert "item_0" in chunks[0]

        finally:
            shutil.rmtree(temp_dir)

    def test_load_file_contents_excel_includes_all_sheets(self, tmp_path):
        pytest.importorskip("openpyxl")
        from npcpy.data.load import load_file_contents

        workbook = tmp_path / "report.xlsx"
        with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
            pd.DataFrame({"city": ["Halifax"]}).to_excel(
                writer, sheet_name="East", index=False
            )
            pd.DataFrame({"city": ["Vancouver"]}).to_excel(
                writer, sheet_name="West", index=False
            )

        content = "".join(load_file_contents(workbook))

        assert "Halifax" in content
        assert "Vancouver" in content
        assert content.index("Sheet: East") < content.index("Halifax")
        assert content.index("Halifax") < content.index("Sheet: West")
        assert content.index("Sheet: West") < content.index("Vancouver")

    def test_load_file_contents_json(self):
        """Test load_file_contents with JSON file"""
        from npcpy.data.load import load_file_contents
        import json

        temp_dir = tempfile.mkdtemp()
        json_file = os.path.join(temp_dir, "test.json")

        try:
            data = {"items": [{"id": i, "name": f"item_{i}"} for i in range(20)]}
            with open(json_file, "w") as f:
                json.dump(data, f, indent=2)

            chunks = load_file_contents(json_file, chunk_size=100)

            assert isinstance(chunks, list)
            assert len(chunks) >= 1
            assert "item_0" in chunks[0]

        finally:
            shutil.rmtree(temp_dir)

    def test_load_file_contents_json_uses_json_loader_formatting(self):
        """JSON files must use load_json and indent=2, not the plain-text path"""
        from npcpy.data.load import load_file_contents
        import json

        temp_dir = tempfile.mkdtemp()
        json_file = os.path.join(temp_dir, "compact.json")

        try:
            data = {"items": [{"id": i, "name": f"item_{i}"} for i in range(3)]}
            with open(json_file, "w") as f:
                json.dump(data, f)

            chunks = load_file_contents(json_file, chunk_size=1000)

            assert "".join(chunks) == json.dumps(data, indent=2)

        finally:
            shutil.rmtree(temp_dir)

    def test_load_file_contents_unsupported(self):
        """Test load_file_contents with unsupported file type"""
        from npcpy.data.load import load_file_contents

        temp_dir = tempfile.mkdtemp()
        unknown_file = os.path.join(temp_dir, "test.unknown")

        try:
            with open(unknown_file, "w") as f:
                f.write("unknown content")

            chunks = load_file_contents(unknown_file)

            assert isinstance(chunks, list)
            assert len(chunks) == 1
            assert "Unsupported file format" in chunks[0]

        finally:
            shutil.rmtree(temp_dir)

    def test_load_file_contents_yml_matches_yaml(self, tmp_path):
        """`.yml` is the same YAML text as `.yaml` and must load the same way."""
        from npcpy.data.load import load_file_contents

        body = "city: Halifax\nregion: East\n"
        yaml_file = tmp_path / "places.yaml"
        yml_file = tmp_path / "places.yml"
        yaml_file.write_text(body, encoding="utf-8")
        yml_file.write_text(body, encoding="utf-8")

        expected = [body.strip()]
        assert load_file_contents(yaml_file) == expected
        assert load_file_contents(yml_file) == expected

    def test_load_file_contents_error_handling(self):
        """Test load_file_contents error handling"""
        from npcpy.data.load import load_file_contents

        chunks = load_file_contents("/nonexistent/file.txt")

        assert isinstance(chunks, list)
        assert len(chunks) == 1
        assert "Error loading file" in chunks[0]


class TestExtensionMap:
    """Test extension map functionality."""

    def test_extension_map(self):
        """Test that extension_map is working correctly"""
        from npcpy.data.load import extension_map

        assert "CSV" in extension_map
        assert extension_map["CSV"] == "documents"
        assert extension_map["PNG"] == "images"
        assert extension_map["MP4"] == "videos"
        assert extension_map["MP3"] == "audio"


class TestLoadExcel:
    """Test Excel file loading - requires openpyxl."""

    def test_load_excel(self):
        """Test Excel file loading"""
        pytest.importorskip("openpyxl")
        from npcpy.data.load import load_excel

        temp_dir = tempfile.mkdtemp()
        excel_file = os.path.join(temp_dir, "test.xlsx")

        try:
            test_data = pd.DataFrame({
                "name": ["Alice", "Bob", "Charlie"],
                "age": [25, 30, 35],
                "salary": [50000, 60000, 70000]
            })
            test_data.to_excel(excel_file, index=False)

            df = load_excel(excel_file)

            assert isinstance(df, pd.DataFrame)
            assert len(df) == 3
            assert "name" in df.columns
            assert df.iloc[0]["name"] == "Alice"

        finally:
            shutil.rmtree(temp_dir)


class TestLoadPDF:
    """Test PDF file loading - requires PyMuPDF."""

    def test_load_pdf(self):
        """Test PDF file loading"""
        fitz = pytest.importorskip("fitz")
        from npcpy.data.load import load_pdf

        temp_dir = tempfile.mkdtemp()
        try:
            pdf_path = os.path.join(temp_dir, "test.pdf")
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 72), "Hello PDF world!")
            doc.save(pdf_path)
            doc.close()

            text = load_pdf(pdf_path)
            assert isinstance(text, str)
            assert "Hello PDF world" in text
        finally:
            shutil.rmtree(temp_dir)


@pytest.mark.parametrize("use_knowledge_store", [False, True])
def test_load_docx_table_text(tmp_path, use_knowledge_store):
    docx = pytest.importorskip("docx")
    from npcpy.data.load import load_docx
    from npcpy.memory.knowledge_store import KnowledgeStore

    document = docx.Document()
    document.add_paragraph("Quarterly results")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "Revenue"
    table.cell(1, 0).text = "North"
    table.cell(1, 1).text = "120"
    document.add_paragraph("Revenue is in thousands.")
    path = str(tmp_path / "results.docx")
    document.save(path)

    load = load_docx
    if use_knowledge_store:
        load = KnowledgeStore(str(tmp_path))._extract_text
    assert load(path).splitlines() == [
        "Quarterly results",
        "Region\tRevenue",
        "North\t120",
        "Revenue is in thousands.",
    ]


@pytest.mark.parametrize("use_knowledge_store", [False, True])
def test_load_pptx_table_text(tmp_path, use_knowledge_store):
    pptx = pytest.importorskip("pptx")
    from npcpy.data.load import load_pptx
    from npcpy.memory.knowledge_store import KnowledgeStore

    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_textbox(0, 0, 1000000, 300000).text = "Quarterly results"
    table = slide.shapes.add_table(2, 2, 0, 300000, 1000000, 600000).table
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "Revenue"
    table.cell(1, 0).text = "North"
    table.cell(1, 1).text = "120"
    path = str(tmp_path / "results.pptx")
    presentation.save(path)

    load = load_pptx
    if use_knowledge_store:
        load = KnowledgeStore(str(tmp_path))._extract_text
    assert load(path).splitlines() == [
        "Quarterly results",
        "Region\tRevenue",
        "North\t120",
    ]


def test_load_pptx_text_of_grouped_shapes(tmp_path):
    pptx = pytest.importorskip("pptx")
    from npcpy.data.load import load_pptx

    presentation = pptx.Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_textbox(0, 0, 1000000, 300000).text = "Process"
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(0, 0, 1000000, 300000).text = "Step 1"
    group.shapes.add_group_shape().shapes.add_textbox(0, 0, 1000000, 300000).text = "Step 2"
    slide.shapes.add_textbox(0, 0, 1000000, 300000).text = "Done"
    path = str(tmp_path / "process.pptx")
    presentation.save(path)

    assert load_pptx(path).splitlines() == ["Process", "Step 1", "Step 2", "Done"]


@pytest.mark.slow
class TestLoadAudio:
    """Test audio file loading - requires faster_whisper (slow, loads model)."""

    def test_load_audio_wav(self, tmp_path):
        """Ensure audio loader returns text (transcript or fallback) for wav files."""
        pytest.importorskip("faster_whisper")
        import wave
        import struct
        from npcpy.data.load import load_audio

        wav_path = tmp_path / "beep.wav"

        with wave.open(str(wav_path), "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<h", 0) * 16000)  # 1 second of silence

        result = load_audio(str(wav_path))
        assert isinstance(result, str)
        assert len(result) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

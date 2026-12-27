import requests

from npcpy.data import audio


class _FakeResponse:
    def __init__(self, payload, text=""):
        self._payload = payload
        self.text = text

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _patch_post(monkeypatch, payload, text=""):
    monkeypatch.setattr(
        requests,
        "post",
        lambda *args, **kwargs: _FakeResponse(payload, text=text),
    )


def test_stt_openai_json_null_text(monkeypatch):
    _patch_post(monkeypatch, {"text": None})

    result = audio.stt_openai(b"audio", api_key="test-key", response_format="json")

    assert result == {"text": ""}


def test_stt_openai_verbose_json_null_fields(monkeypatch):
    _patch_post(
        monkeypatch,
        {"text": None, "language": None, "duration": None, "segments": None},
    )

    result = audio.stt_openai(
        b"audio", api_key="test-key", response_format="verbose_json"
    )

    assert result == {
        "text": "",
        "language": "en",
        "duration": None,
        "segments": [],
    }


def test_stt_openai_null_json_body(monkeypatch):
    _patch_post(monkeypatch, None)

    result = audio.stt_openai(b"audio", api_key="test-key", response_format="json")

    assert result == {"text": ""}


def test_stt_elevenlabs_null_fields(monkeypatch):
    _patch_post(
        monkeypatch,
        {"text": None, "language_code": None, "words": None},
    )

    result = audio.stt_elevenlabs(b"audio", api_key="test-key")

    assert result == {"text": "", "language": None, "words": []}


def test_stt_groq_null_text(monkeypatch):
    _patch_post(monkeypatch, {"text": None})

    result = audio.stt_groq(b"audio", api_key="test-key")

    assert result == {"text": ""}


def test_speech_to_text_cloud_engines_null_text(monkeypatch):
    _patch_post(monkeypatch, {"text": None})

    for engine in ("openai", "elevenlabs", "groq"):
        result = audio.speech_to_text(b"audio", engine=engine, api_key="test-key")
        assert result["text"] == ""

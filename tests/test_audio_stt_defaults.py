import sys
import types

from npcpy.data import audio

# gemini-1.0-* and gemini-1.5-* models are no longer served by the Gemini API.
RETIRED_PREFIXES = ("gemini-1.0", "gemini-1.5")


def _install_fake_genai(monkeypatch):
    created = []

    class FakeModel:
        def __init__(self, model_name):
            created.append(model_name)

        def generate_content(self, parts):
            return types.SimpleNamespace(text=" hello ")

    genai = types.ModuleType("google.generativeai")
    genai.configure = lambda api_key: None
    genai.GenerativeModel = FakeModel
    google = types.ModuleType("google")
    google.generativeai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.generativeai", genai)
    return created


def test_stt_gemini_default_model_is_not_retired(monkeypatch):
    created = _install_fake_genai(monkeypatch)

    result = audio.stt_gemini(b"audio", api_key="test-key")

    assert result == {"text": "hello"}
    assert created and not created[0].startswith(RETIRED_PREFIXES)


def test_speech_to_text_gemini_default_model_is_not_retired(monkeypatch):
    created = _install_fake_genai(monkeypatch)

    audio.speech_to_text(b"audio", engine="gemini", api_key="test-key")

    assert created and not created[0].startswith(RETIRED_PREFIXES)

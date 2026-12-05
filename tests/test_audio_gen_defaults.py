import asyncio
import base64
import json
import sys
import types

import pytest
import requests

from npcpy.gen import audio_gen

# gemini-2.0-flash-exp is no longer served by the Gemini API.
RETIRED = {"gemini-2.0-flash-exp"}


def test_gemini_live_connect_default_model_is_not_retired(monkeypatch):
    sent = []

    class FakeWebSocket:
        async def send(self, message):
            sent.append(json.loads(message))

        async def recv(self):
            return json.dumps({"setupComplete": {}})

    async def connect(url):
        return FakeWebSocket()

    monkeypatch.setitem(sys.modules, "websockets", types.SimpleNamespace(connect=connect))

    asyncio.run(audio_gen.gemini_live_connect(api_key="test-key"))

    model = sent[0]["setup"]["model"].removeprefix("models/")
    assert model not in RETIRED


def test_openai_realtime_tts_uses_ga_api(monkeypatch):
    sent = []
    seen = {}
    events = [
        {
            "type": "response.output_audio.delta",
            "delta": base64.b64encode(b"\x01\x02").decode(),
        },
        {"type": "response.done"},
    ]

    class FakeWebSocket:
        async def send(self, message):
            sent.append(json.loads(message))

        async def recv(self):
            return json.dumps({"type": "session.created"})

        async def __aiter__(self):
            for event in events:
                yield json.dumps(event)

        async def close(self):
            pass

    async def connect(url, additional_headers=None):
        seen["url"] = url
        seen["headers"] = additional_headers
        return FakeWebSocket()

    monkeypatch.setitem(sys.modules, "websockets", types.SimpleNamespace(connect=connect))

    audio = asyncio.run(audio_gen.tts_openai_realtime("hi", api_key="test-key"))

    assert audio == b"\x01\x02"
    assert "OpenAI-Beta" not in seen["headers"]
    assert "gpt-4o-realtime-preview" not in seen["url"]
    session = sent[0]["session"]
    assert session["type"] == "realtime"
    assert session["audio"]["output"]["voice"] == "alloy"


def test_kokoro_forwards_explicit_lang_code(monkeypatch):
    def fake_tts(text, *, voice, lang_code, speed):
        assert (text, voice, lang_code, speed) == ("Bonjour", "ff_siwis", "f", 1.2)
        return b"wav"

    monkeypatch.setattr(audio_gen, "tts_kokoro", fake_tts)

    assert audio_gen.text_to_speech(
        "Bonjour", engine="kokoro", voice="ff_siwis", lang_code="f", speed=1.2
    ) == b"wav"


def test_kokoro_infers_lang_code_from_voice(monkeypatch):
    def fake_tts(text, *, voice, lang_code):
        assert (text, voice, lang_code) == ("Hello", "bf_emma", "b")
        return b"wav"

    monkeypatch.setattr(audio_gen, "tts_kokoro", fake_tts)

    assert audio_gen.text_to_speech("Hello", engine="kokoro", voice="bf_emma") == b"wav"


class _QuietResponse:
    content = b"sfx-bytes"

    def raise_for_status(self):
        return None


def test_generate_music_fallback_sends_elevenlabs_its_own_key(monkeypatch):
    """A Replicate token must not authenticate the ElevenLabs fallback."""
    monkeypatch.setenv("ELEVENLABS_API_KEY", "eleven-env-key")
    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
    monkeypatch.delenv("REPLICATE_API_KEY", raising=False)

    def fail_replicate(prompt, duration=10, model="meta/musicgen", version=None, api_key=None):
        assert api_key == "r8_replicate_secret"
        raise RuntimeError("replicate down")

    def fail_local(prompt, duration=10, model="facebook/musicgen-small"):
        raise RuntimeError("no local model")

    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["key"] = (headers or {}).get("xi-api-key")
        return _QuietResponse()

    monkeypatch.setattr(audio_gen, "music_replicate", fail_replicate)
    monkeypatch.setattr(audio_gen, "music_musicgen_local", fail_local)
    monkeypatch.setattr(requests, "post", fake_post)

    result = audio_gen.generate_music(
        "soft rain", provider="replicate", api_key="r8_replicate_secret"
    )

    assert captured["url"] == "https://api.elevenlabs.io/v1/sound-generation"
    assert captured["key"] == "eleven-env-key"
    assert result["provider"] == "elevenlabs"
    assert result["audio"] == b"sfx-bytes"


def test_generate_music_fallback_skips_elevenlabs_without_its_key(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
    monkeypatch.delenv("REPLICATE_API_KEY", raising=False)
    calls = []

    def fail_replicate(prompt, duration=10, model="meta/musicgen", version=None, api_key=None):
        calls.append("replicate")
        raise RuntimeError("replicate down")

    def fail_local(prompt, duration=10, model="facebook/musicgen-small"):
        calls.append("local")
        raise RuntimeError("no local model")

    def fail_eleven(prompt, duration=10.0, api_key=None):
        calls.append("elevenlabs")
        raise RuntimeError("elevenlabs called")

    monkeypatch.setattr(audio_gen, "music_replicate", fail_replicate)
    monkeypatch.setattr(audio_gen, "music_musicgen_local", fail_local)
    monkeypatch.setattr(audio_gen, "music_elevenlabs_sfx", fail_eleven)

    with pytest.raises(RuntimeError, match="no ELEVENLABS_API_KEY"):
        audio_gen.generate_music("soft rain", provider="replicate", api_key="r8_replicate_secret")

    assert "elevenlabs" not in calls


def test_generate_music_fallback_does_not_send_elevenlabs_key_to_replicate(monkeypatch):
    monkeypatch.setenv("REPLICATE_API_TOKEN", "r8_env_token")
    monkeypatch.delenv("REPLICATE_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    seen = {}

    def fail_eleven(prompt, duration=10.0, api_key=None):
        seen["eleven_key"] = api_key
        raise RuntimeError("eleven down")

    def fail_local(prompt, duration=10, model="facebook/musicgen-small"):
        raise RuntimeError("no local model")

    def capture_replicate(prompt, duration=10, model="meta/musicgen", version=None, api_key=None):
        seen["replicate_key"] = api_key
        return b"wav-bytes"

    monkeypatch.setattr(audio_gen, "music_elevenlabs_sfx", fail_eleven)
    monkeypatch.setattr(audio_gen, "music_musicgen_local", fail_local)
    monkeypatch.setattr(audio_gen, "music_replicate", capture_replicate)

    result = audio_gen.generate_music(
        "soft rain", provider="elevenlabs", api_key="eleven-explicit"
    )

    assert seen["eleven_key"] == "eleven-explicit"
    assert seen["replicate_key"] != "eleven-explicit"
    assert result["provider"] == "replicate"
    assert result["audio"] == b"wav-bytes"


def test_tts_elevenlabs_stream_ignores_null_audio_frames(monkeypatch):
    events = [
        {"audio": base64.b64encode(b"\x01\x02").decode()},
        {"audio": None, "normalizedAlignment": {}},
        {"audio": "", "isFinal": False},
        {"audio": None, "isFinal": True},
    ]

    class FakeWebSocket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def send(self, message):
            pass

        async def __aiter__(self):
            for event in events:
                yield json.dumps(event)

    def connect(url):
        return FakeWebSocket()

    monkeypatch.setitem(sys.modules, "websockets", types.SimpleNamespace(connect=connect))

    chunks = []
    audio = asyncio.run(
        audio_gen.tts_elevenlabs_stream("hello", api_key="test-key", on_chunk=chunks.append)
    )

    assert audio == b"\x01\x02"
    assert chunks == [b"\x01\x02"]



def _fake_realtime_websocket(events):
    class FakeWebSocket:
        async def __aiter__(self):
            for event in events:
                yield json.dumps(event)

    return FakeWebSocket()


def test_openai_realtime_receive_raises_on_error_event():
    ws = _fake_realtime_websocket([
        {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "Invalid value: 'nova'"},
        },
        {"type": "response.done", "response": {"status": "completed"}},
    ])

    with pytest.raises(Exception, match="Invalid value: 'nova'"):
        asyncio.run(audio_gen.openai_realtime_receive(ws))


def test_openai_realtime_receive_raises_on_failed_response():
    ws = _fake_realtime_websocket([
        {
            "type": "response.done",
            "response": {
                "status": "failed",
                "status_details": {"error": {"message": "insufficient_quota"}},
            },
        },
    ])

    with pytest.raises(Exception, match="insufficient_quota"):
        asyncio.run(audio_gen.openai_realtime_receive(ws))

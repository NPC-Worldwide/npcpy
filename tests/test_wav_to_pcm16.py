import struct

import pytest
from npcpy.gen.audio_gen import pcm16_to_wav, wav_to_pcm16


def test_wav_to_pcm16_roundtrip():
    pcm = b"\x01\x02\x03\x04" * 10
    wav = pcm16_to_wav(pcm, sample_rate=16000, channels=1)
    out_pcm, rate = wav_to_pcm16(wav)
    assert out_pcm == pcm
    assert rate == 16000


def test_wav_to_pcm16_truncated_fmt_chunk_raises_value_error():
    # RIFF header (12 bytes) + 'fmt ' header (8 bytes) + only 4 bytes of fmt payload (need >= 8 for sample_rate)
    wav = (
        b"RIFF"
        + struct.pack("<I", 16)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", 16)
        + b"\x01\x00\x01\x00"
    )
    with pytest.raises(ValueError, match="Invalid|Truncated|WAV|fmt"):
        wav_to_pcm16(wav)


def test_wav_to_pcm16_undersized_fmt_chunk_raises_value_error():
    # 'fmt ' chunk declaring size 4 (< 8 bytes needed to contain sample_rate), followed by 'data'
    wav = (
        b"RIFF"
        + struct.pack("<I", 24)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", 4)
        + b"\x01\x00\x01\x00"
        + b"data"
        + struct.pack("<I", 4)
        + b"\x00\x00\x00\x00"
    )
    with pytest.raises(ValueError, match="Invalid|Truncated|WAV|fmt"):
        wav_to_pcm16(wav)


def test_wav_to_pcm16_odd_sized_chunk_padding():
    # RIFF chunks with odd sizes are padded with 1 extra byte
    junk_payload = b"abc"  # 3 bytes (odd) + 1 pad byte
    fmt_payload = struct.pack("<HHIIHH", 1, 1, 22050, 44100, 2, 16)
    pcm = b"\x10\x20\x30\x40"
    body = (
        b"WAVE"
        + b"JUNK"
        + struct.pack("<I", len(junk_payload))
        + junk_payload
        + b"\x00"
        + b"fmt "
        + struct.pack("<I", len(fmt_payload))
        + fmt_payload
        + b"data"
        + struct.pack("<I", len(pcm))
        + pcm
    )
    wav = b"RIFF" + struct.pack("<I", len(body)) + body
    out_pcm, rate = wav_to_pcm16(wav)
    assert out_pcm == pcm
    assert rate == 22050


def test_wav_to_pcm16_empty_data_chunk_at_eof():
    wav = pcm16_to_wav(b"", sample_rate=8000, channels=1)
    out_pcm, rate = wav_to_pcm16(wav)
    assert out_pcm == b""
    assert rate == 8000


def test_wav_to_pcm16_invalid_header_raises_value_error():
    with pytest.raises(ValueError, match="Invalid WAV"):
        wav_to_pcm16(b"not a wav")


def test_wav_to_pcm16_missing_data_chunk_raises_value_error():
    fmt_payload = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_payload)) + fmt_payload
    wav = b"RIFF" + struct.pack("<I", len(body)) + body
    with pytest.raises(ValueError, match="No data chunk"):
        wav_to_pcm16(wav)

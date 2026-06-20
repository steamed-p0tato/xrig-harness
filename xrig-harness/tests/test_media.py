"""Audio transcode (xrig.media). Skipped if PyAV isn't installed."""

import base64
import io
import math
import struct
import wave

import pytest

pytest.importorskip("av")  # the 'channels' extra; bundles ffmpeg

from xrig.media import audio_to_wav_b64


def _make_wav(rate=44100, secs=0.3) -> bytes:
    """A 2-channel 44.1kHz WAV — different layout/rate than the 16k mono target."""
    buf = io.BytesIO()
    w = wave.open(buf, "wb")
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(rate)
    frames = bytearray()
    for t in range(int(rate * secs)):
        v = int(2000 * math.sin(2 * math.pi * 440 * t / rate))
        frames += struct.pack("<hh", v, v)
    w.writeframes(bytes(frames))
    w.close()
    return buf.getvalue()


def test_audio_to_wav_b64_decodes_and_resamples_to_16k_mono():
    out = audio_to_wav_b64(_make_wav())
    assert out
    wav = base64.b64decode(out)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    r = wave.open(io.BytesIO(wav))
    assert r.getframerate() == 16000
    assert r.getnchannels() == 1


def test_audio_to_wav_b64_returns_none_on_garbage():
    assert audio_to_wav_b64(b"this is not audio") is None

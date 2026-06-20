"""Media helpers.

Vision/audio models served via Ollama's OpenAI endpoint accept WAV audio but not
WhatsApp's native OGG/Opus voice notes, so we transcode with PyAV (whose pip wheel
bundles ffmpeg — no system install). Images are passed through untouched.
"""

from __future__ import annotations

import base64
import io
import logging
import wave

log = logging.getLogger("xrig.media")


def audio_to_wav_b64(data: bytes) -> str | None:
    """Decode any ffmpeg-supported audio (e.g. a WhatsApp ogg/opus voice note)
    into 16 kHz mono 16-bit WAV, returned base64-encoded. ``None`` on failure."""
    try:
        import av  # optional 'channels' dep; bundles ffmpeg
    except ImportError:
        log.warning("PyAV not installed — cannot transcode audio (uv sync --extra channels)")
        return None
    try:
        container = av.open(io.BytesIO(data))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        pcm = bytearray()
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                pcm += bytes(resampled.planes[0])[: resampled.samples * 2]
        container.close()
        out = io.BytesIO()
        w = wave.open(out, "wb")
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(pcm))
        w.close()
        return base64.b64encode(out.getvalue()).decode()
    except Exception as exc:  # noqa: BLE001 — never let a bad clip crash the caller
        log.warning("audio transcode failed: %s", exc)
        return None

# SPDX-License-Identifier: MIT
"""Audio for ``POST /v1/audio/transcriptions`` (xllama ADR 0016).

The console takes a WAV file of 16-bit PCM, at most 30 seconds long, in a
body of at most 8 MiB, and decodes nothing else. These checks run before an
upload, so a wrong file gets a clear message instead of a 415 or a 413.
"""

from __future__ import annotations

import io
import wave

from xllama_remote.api.errors import XlrError

MAX_SECONDS = 30.0
MAX_BYTES = 8 * 1024 * 1024
RATE = 16_000  # what Whisper reads; the console resamples other rates


def check_wav(data: bytes) -> float:
    """The clip's length in seconds; XlrError when the console would refuse it."""
    if len(data) > MAX_BYTES:
        raise XlrError(
            f"The audio is {len(data) / 1048576:.1f} MiB; the console takes at most 8 MiB."
        )
    try:
        with wave.open(io.BytesIO(data)) as clip:
            if clip.getcomptype() != "NONE" or clip.getsampwidth() != 2:
                raise XlrError("The audio must be 16-bit PCM WAV.")
            rate, frames = clip.getframerate(), clip.getnframes()
    except (wave.Error, EOFError) as exc:
        raise XlrError(
            f"Not a WAV file the console can read ({exc}); convert it to 16-bit PCM WAV."
        ) from exc
    seconds = frames / rate if rate else 0.0
    if seconds > MAX_SECONDS:
        raise XlrError(f"The audio is {seconds:.1f} s long; the console takes at most 30 s.")
    return seconds


def wav_bytes(pcm: bytes, *, rate: int = RATE, channels: int = 1) -> bytes:
    """16-bit PCM samples as a WAV file, in memory."""
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setnchannels(channels)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(pcm)
    return out.getvalue()

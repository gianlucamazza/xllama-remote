"""api/audio: what the console's transcription route accepts, checked before an upload."""

from __future__ import annotations

import io
import wave

import pytest

from xllama_remote.api.audio import MAX_BYTES, check_wav, wav_bytes
from xllama_remote.api.errors import XlrError


def _clip(seconds: float, *, rate: int = 16_000, width: int = 2) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(width)
        clip.setframerate(rate)
        clip.writeframes(b"\0" * int(seconds * rate) * width)
    return out.getvalue()


def test_a_pcm16_wav_up_to_30_seconds_is_accepted_with_its_length() -> None:
    assert check_wav(_clip(2.5)) == 2.5
    assert check_wav(_clip(30, rate=8_000)) == 30.0  # any rate: the console resamples


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_clip(30.5), "30.5 s long; the console takes at most 30 s"),
        (_clip(1, width=1), "16-bit PCM WAV"),
        (b"ID3\x04fake mp3", "Not a WAV file"),
        (b"", "Not a WAV file"),
        (b"\0" * (MAX_BYTES + 1), "takes at most 8 MiB"),
    ],
)
def test_what_the_console_would_refuse_is_named_before_sending(data: bytes, message: str) -> None:
    with pytest.raises(XlrError, match=message):
        check_wav(data)


def test_samples_become_a_wav_the_check_accepts() -> None:
    data = wav_bytes(b"\1\0" * 16_000)
    assert check_wav(data) == 1.0
    with wave.open(io.BytesIO(data)) as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, 16_000)

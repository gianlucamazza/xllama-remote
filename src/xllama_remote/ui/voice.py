# SPDX-License-Identifier: MIT
"""Voice input for the fullscreen chat: record here, transcribe on the console.

The microphone is read with sounddevice (PortAudio), from the ``voice`` extra,
as 16-bit mono at 16 kHz into memory, at most 30 seconds (the console's limit,
api/audio.py). Nothing is written to disk and nothing is recognized here: the
clip goes to ``POST /v1/audio/transcriptions`` and the text comes back into
the draft, for the user to read before sending.

A terminal reports no key release, so recording is a toggle: Ctrl+G or
``/voice`` starts it, Enter or Ctrl+G stops and transcribes, Esc discards.
"""

from __future__ import annotations

import importlib
import importlib.util
import threading
import time
from collections.abc import Callable
from typing import Any, Literal, Protocol

from xllama_remote.api.audio import MAX_SECONDS, RATE, wav_bytes
from xllama_remote.api.errors import XlrError

State = Literal["idle", "recording", "transcribing"]

NO_EXTRA = (
    "Voice input needs the voice extra: "
    "uv tool install --force 'xllama-remote[voice]' (or pip install 'xllama-remote[voice]')."
)
NO_PORTAUDIO = (
    "Voice input needs the PortAudio library on this machine "
    "(Arch: pacman -S portaudio · Debian/Ubuntu: apt install libportaudio2)."
)
MAX_FRAMES = int(MAX_SECONDS * RATE)


def installed() -> bool:
    """The voice extra is installed (whether a microphone works is known at start)."""
    return importlib.util.find_spec("sounddevice") is not None


class Recorder(Protocol):
    def start(self) -> None: ...
    def stop(self) -> bytes: ...  # 16-bit mono PCM at RATE
    @property
    def seconds(self) -> float: ...


class Microphone:
    """The default input device, read by a PortAudio callback thread."""

    def __init__(self) -> None:
        try:
            self._sd: Any = importlib.import_module("sounddevice")
        except ImportError as exc:
            raise XlrError(NO_EXTRA) from exc
        except OSError as exc:  # sounddevice imports, PortAudio does not load
            raise XlrError(NO_PORTAUDIO) from exc
        self._lock = threading.Lock()
        self._chunks: list[bytes] = []
        self._frames = 0
        self._stream: Any = None

    def _take(self, indata: Any, frames: int, _time: Any, _status: Any) -> None:
        with self._lock:
            keep = min(frames, MAX_FRAMES - self._frames)
            if keep > 0:
                self._chunks.append(bytes(indata)[: keep * 2])
                self._frames += keep

    def start(self) -> None:
        try:
            stream = self._sd.RawInputStream(
                samplerate=RATE, channels=1, dtype="int16", callback=self._take
            )
            stream.start()
        except self._sd.PortAudioError as exc:
            raise XlrError(f"No microphone to record from: {exc}") from exc
        self._stream = stream

    def stop(self) -> bytes:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        with self._lock:
            return b"".join(self._chunks)

    @property
    def seconds(self) -> float:
        with self._lock:
            return self._frames / RATE


class VoiceInput:
    """idle → recording → transcribing → idle.

    ``check`` runs before the microphone opens (the console can transcribe);
    ``transcribe`` turns a WAV into text and runs on the caller's thread."""

    def __init__(
        self,
        transcribe: Callable[[bytes], str],
        *,
        check: Callable[[], None] = lambda: None,
        recorder: Callable[[], Recorder] = Microphone,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._transcribe = transcribe
        self._check = check
        self._open = recorder
        self._clock = clock
        self._lock = threading.Lock()
        self._recorder: Recorder | None = None
        self._started = 0.0
        self.state: State = "idle"

    @property
    def elapsed(self) -> float:
        """Seconds since recording or transcribing started."""
        return self._clock() - self._started if self.state != "idle" else 0.0

    @property
    def full(self) -> bool:
        """The clip reached the console's 30 seconds: time to stop."""
        recorder = self._recorder
        return recorder is not None and recorder.seconds >= MAX_SECONDS

    def start(self) -> None:
        """Open the microphone; XlrError (nothing recorded) says why it cannot."""
        with self._lock:
            if self.state != "idle":
                return
            self._check()
            recorder = self._open()
            recorder.start()
            self._recorder, self.state, self._started = recorder, "recording", self._clock()

    def cancel(self) -> None:
        """Stop recording and drop the audio."""
        with self._lock:
            recorder, self._recorder = self._recorder, None
            if recorder is not None:
                recorder.stop()
            if self.state == "recording":
                self.state = "idle"

    def finish(self) -> str:
        """Stop and transcribe: the text ('' when nothing was heard). Blocks for
        the console's answer; the state is idle again when it returns or raises."""
        with self._lock:
            recorder, self._recorder = self._recorder, None
            if recorder is None or self.state != "recording":
                return ""
            pcm = recorder.stop()
            self.state, self._started = "transcribing", self._clock()
        try:
            return self._transcribe(wav_bytes(pcm)).strip() if pcm else ""
        finally:
            self.state = "idle"

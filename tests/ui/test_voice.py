# SPDX-License-Identifier: MIT
"""ui/voice: record, stop, discard and transcribe, without a microphone."""

from __future__ import annotations

import io
import threading
import wave
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from xllama_remote.api.audio import MAX_SECONDS, RATE
from xllama_remote.api.errors import XlrError
from xllama_remote.api.wire import ModelInfo
from xllama_remote.ui import voice as voice_mod
from xllama_remote.ui.fullscreen import FullscreenChat
from xllama_remote.ui.repl import Repl, ReplState
from xllama_remote.ui.voice import NO_EXTRA, NO_PORTAUDIO, Microphone, VoiceInput


class FakeRecorder:
    def __init__(self, pcm: bytes = b"\1\0" * RATE, *, fail: str = "") -> None:
        self.pcm, self.fail = pcm, fail
        self.started = self.stopped = 0

    def start(self) -> None:
        if self.fail:
            raise XlrError(self.fail)
        self.started += 1

    def stop(self) -> bytes:
        self.stopped += 1
        return self.pcm

    @property
    def seconds(self) -> float:
        return len(self.pcm) / 2 / RATE


def _voice(recorder: FakeRecorder, heard: list[bytes], **kw: Any) -> VoiceInput:
    def transcribe(wav: bytes) -> str:
        heard.append(wav)
        return " ciao mondo "

    return VoiceInput(transcribe, recorder=lambda: recorder, **kw)


def test_a_recording_is_sent_as_wav_and_comes_back_as_text() -> None:
    recorder, heard = FakeRecorder(), []
    times = iter([10.0, 13.5, 14.0])
    voice = _voice(recorder, heard, clock=lambda: next(times))
    voice.start()
    assert voice.state == "recording" and voice.elapsed == 3.5
    voice.start()  # already recording: nothing new opens
    assert recorder.started == 1
    assert voice.finish() == "ciao mondo" and voice.state == "idle"
    with wave.open(io.BytesIO(heard[0])) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getnframes()) == (RATE, 1, RATE)
    assert voice.finish() == ""  # nothing recording: nothing sent
    assert len(heard) == 1


def test_discarded_or_silent_audio_is_never_sent() -> None:
    recorder, heard = FakeRecorder(), []
    voice = _voice(recorder, heard)
    voice.start()
    voice.cancel()
    assert voice.state == "idle" and recorder.stopped == 1
    empty = _voice(FakeRecorder(b""), heard)
    empty.start()
    assert empty.finish() == "" and heard == []


def test_a_failed_check_microphone_or_transcription_leaves_it_idle() -> None:
    heard: list[bytes] = []

    def refuse() -> None:
        raise XlrError("no transcriptions")

    refused = _voice(FakeRecorder(), heard, check=refuse)
    with pytest.raises(XlrError, match="no transcriptions"):
        refused.start()
    assert refused.state == "idle"
    no_mic = _voice(FakeRecorder(fail="No microphone"), heard)
    with pytest.raises(XlrError, match="No microphone"):
        no_mic.start()
    assert no_mic.state == "idle"

    def broken(_wav: bytes) -> str:
        raise XlrError("transcription timed out")

    failing = VoiceInput(broken, recorder=FakeRecorder)
    failing.start()
    with pytest.raises(XlrError):
        failing.finish()
    assert failing.state == "idle"


def test_full_at_the_consoles_30_seconds() -> None:
    voice = _voice(FakeRecorder(b"\0\0" * int(RATE * MAX_SECONDS)), [])
    assert not voice.full
    voice.start()
    assert voice.full


def test_the_microphone_keeps_at_most_30_seconds_and_names_what_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PortAudioError(Exception):
        pass

    opened: list[dict[str, Any]] = []

    class Stream:
        def __init__(self, **kw: Any) -> None:
            opened.append(kw)

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    fake_sd = SimpleNamespace(RawInputStream=Stream, PortAudioError=PortAudioError)
    monkeypatch.setattr(voice_mod.importlib, "import_module", lambda _name: fake_sd)
    mic = Microphone()  # CI runners have no PortAudio: a stand-in module
    mic.start()
    assert opened[0]["samplerate"] == RATE and opened[0]["channels"] == 1
    assert opened[0]["dtype"] == "int16"
    block = b"\1\0" * RATE
    for _ in range(int(MAX_SECONDS) + 2):
        mic._take(block, RATE, None, None)
    assert mic.seconds == MAX_SECONDS and len(mic.stop()) == int(MAX_SECONDS) * RATE * 2

    def missing(name: str) -> object:
        raise ImportError(name)

    def no_portaudio(_name: str) -> object:
        raise OSError("PortAudio library not found")

    monkeypatch.setattr(voice_mod.importlib, "import_module", missing)
    with pytest.raises(XlrError, match="voice extra") as extra:
        Microphone()
    assert str(extra.value) == NO_EXTRA
    monkeypatch.setattr(voice_mod.importlib, "import_module", no_portaudio)
    with pytest.raises(XlrError) as lib:
        Microphone()
    assert str(lib.value) == NO_PORTAUDIO


class FakeSpeech:
    def __init__(self, capabilities: dict[str, bool] | None) -> None:
        self.capabilities = capabilities
        self.sent: list[dict[str, Any]] = []

    def server_info(self) -> dict[str, Any]:
        caps = self.capabilities
        return {"status": "ok"} if caps is None else {"status": "ok", "capabilities": caps}

    def transcribe(self, wav: bytes, **kw: Any) -> str:
        self.sent.append(kw)
        return "testo"


def _repl(speech: FakeSpeech, models: list[ModelInfo]) -> tuple[Repl, io.StringIO]:
    err = io.StringIO()
    repl = Repl(
        speech,  # type-compatible where it is used: server_info, transcribe
        ReplState(model="lfm25-350m", language="it"),
        session=None,
        agent_factory=lambda _s: pytest.fail("unexpected inference"),
        out=io.StringIO(),
        err=err,
    )
    repl.list_models = lambda: models
    return repl, err


def test_repl_voice_uses_the_first_speech_model_and_the_reply_language() -> None:
    listed = [
        ModelInfo("lfm25-350m", active=True),
        ModelInfo("whisper-small-dml-fp16", raw={"role": "transcription"}),
    ]
    speech = FakeSpeech({"transcriptions": True})
    repl, err = _repl(speech, listed)
    repl.voice_check()
    assert repl.transcribe(b"wav") == "testo"
    assert speech.sent == [{"model": "whisper-small-dml-fp16", "language": "it"}]
    started: list[bool] = []
    repl.process_line("/voice")
    assert "fullscreen chat" in err.getvalue()  # no screen: says so, records nothing
    repl.start_voice = lambda: started.append(True)
    repl.process_line("/voice whisper-base-cpu-fp32")
    repl.transcribe(b"wav")
    assert started == [True] and speech.sent[-1]["model"] == "whisper-base-cpu-fp32"


def test_repl_voice_refuses_a_console_without_transcriptions_or_a_model() -> None:
    repl, _err = _repl(FakeSpeech({"tools": True}), [ModelInfo("lfm25-350m")])
    with pytest.raises(XlrError, match="does not transcribe"):
        repl.voice_check()
    old, _ = _repl(FakeSpeech(None), [ModelInfo("lfm25-350m")])
    old.voice_check()  # a server that reports no capabilities is tried
    with pytest.raises(XlrError, match="xlr model pull whisper-base-cpu-fp32"):
        old.transcribe(b"wav")


def _drive(
    chat: FullscreenChat, steps: list[tuple[Callable[[], bool], str]], send: Callable[[str], None]
) -> None:
    """Send each step's keys once its condition holds after a render."""

    def after_render(_app: object) -> None:
        if steps and steps[0][0]():
            send(steps.pop(0)[1])

    chat._app.after_render += after_render


def test_ctrl_g_records_enter_puts_the_text_in_the_draft_esc_discards() -> None:
    recorder, heard = FakeRecorder(), []
    submitted: list[str] = []
    done = threading.Event()
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        voice = _voice(recorder, heard)
        chat = FullscreenChat(lambda: "model", tuple, voice=voice)
        _drive(
            chat,
            [
                (lambda: voice.state == "recording", "\r"),  # stop: transcribe
                (lambda: chat._draft.text == "ciao mondo", "\r"),  # send what came back
                (lambda: bool(submitted), "\x07"),  # record again
                (lambda: voice.state == "recording", "\x1b"),  # discard
                (lambda: voice.state == "idle" and recorder.stopped == 2, "\x04"),
            ],
            inp.send_text,
        )

        def submit(text: str) -> None:
            submitted.append(text)
            chat.finish()

        inp.send_text("\x07")
        chat.run(submit, done.set)
    assert submitted == ["ciao mondo"] and len(heard) == 1 and recorder.started == 2


def test_the_status_line_shows_the_recording_time_and_what_stops_it() -> None:
    times = iter([0.0, 7.2, 7.2, 9.0, 9.0])
    voice = VoiceInput(lambda _w: "", recorder=FakeRecorder, clock=lambda: next(times))
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple, voice=voice)
        idle = "".join(text for _style, text, *_ in chat._status(120))
        assert "Ctrl+G voice" in idle
        voice.start()
        line = "".join(text for _style, text, *_ in chat._status(120))
    assert "● Recording 0:07 / 0:30" in line and "Enter stops" in line and "Esc discards" in line

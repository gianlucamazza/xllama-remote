# SPDX-License-Identifier: MIT
"""A conversation that lives in the local daemon, driven like a local one (#43).

:class:`RemoteRuntime` has the surface the REPL uses from ``SessionRuntime``
(``harness.runtime.Runtime``). Turns are posted to the daemon and its events
are turned back into the same callbacks: text and reasoning deltas, agent
events, and approval questions answered with the caller's ``approve``. The
daemon owns the session file, the model rules and the console; this side keeps
a copy of the state for display (status bar, /history, the context estimate).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from xllama_remote.api.client import RequestProgress, XllamaClient
from xllama_remote.api.errors import ApiBusyError, XlrError
from xllama_remote.api.wire import ModelInfo, StreamEvent
from xllama_remote.daemon import codes, turn_end
from xllama_remote.daemon.client import DaemonClient, DaemonError, StreamLost
from xllama_remote.daemon.gate import MAX_WAITING_TURNS
from xllama_remote.daemon.turn_end import Event
from xllama_remote.harness.agent_types import (
    REPLIED,
    AgentEvent,
    AgentResult,
    TurnLimits,
    event_kind,
)
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.model_choice import Downloadable
from xllama_remote.harness.models import ModelProfile
from xllama_remote.harness.permissions import ApprovalRequest, Decision
from xllama_remote.harness.runtime import (
    ChatReply,
    Compacted,
    ConversationState,
    ModelSwitch,
    NotCompacted,
    RuntimeBase,
)
from xllama_remote.harness.sandbox import Confinement

S = TypeVar("S", bound=ConversationState)
RECONNECTS = 5  # event stream drops in a row resumed with Last-Event-ID before giving up
POST_WAIT_S = 15.0  # how long a message waits for a turn that is still ending
END = ("done", "error", "cancelled")


@dataclass(frozen=True)
class RemoteSession:
    id: str
    title: str = ""


class RemoteRuntime(RuntimeBase[S]):
    def __init__(
        self,
        daemon: DaemonClient,
        state: S,
        session_id: str,
        *,
        approve: Callable[[ApprovalRequest], bool] | None = None,
        console: XllamaClient | None = None,
    ) -> None:
        self.daemon = daemon
        self.state = state
        self._session = RemoteSession(session_id)
        self.approve = approve  # None: every question is declined
        self._console = console  # model lists and profiles only, never compute
        self.last_usage: tuple[str | None, dict[str, int]] | None = None
        self.context_reported: int | None = None
        self.profile_for: Callable[[str | None], ModelProfile] | None = None
        self.list_models: Callable[[], Sequence[ModelInfo]] | None = None
        self.list_catalog: Callable[[], Downloadable] | None = None
        self.backend_kind = "openai"
        self._shell: Confinement | None = None  # the daemon's, from its state
        self._full = False
        # Where a turn's ``queue`` events go when the turn itself takes no
        # agent events (a chat turn); the REPL shows them as a status line.
        self.on_queue: Callable[[AgentEvent], None] | None = None

    @property
    def client(self) -> XllamaClient | None:
        return self._console

    @property
    def session(self) -> RemoteSession:
        return self._session

    @property
    def id(self) -> str:
        return self._session.id

    # -- state ----------------------------------------------------------------

    def apply_profile(self, prof: ModelProfile) -> None:
        """Nothing here: the daemon applies the profile to the session it runs,
        and :meth:`sync` reads its context, reply budget and tool count. The
        client's own profile (another config, another models.dev cache) must
        not overwrite them."""

    def _apply(self, remote: dict[str, Any]) -> None:
        st = self.state
        st.model = remote.get("model", st.model)
        st.tools = remote.get("tools", st.tools)
        if "cwd" in remote:
            st.cwd = Path(remote["cwd"]) if remote["cwd"] is not None else None
        st.show_thinking = remote.get("show_thinking", st.show_thinking)
        st.language = remote.get("language", st.language)
        for name in ("n_ctx", "max_tokens", "max_tools"):
            if isinstance(remote.get(name), int):
                setattr(st, name, remote[name])
        if isinstance(remote.get("reasoning"), bool):
            st.reasoning = remote["reasoning"]
        if isinstance(remote.get("model_calls_tools"), bool):
            st.model_calls_tools = remote["model_calls_tools"]
        if "shell" in remote:  # null: this session's tools have no run_shell
            self._shell = Confinement.from_json(remote["shell"])

    def shell_confinement(self) -> Confinement | None:
        """How ``run_shell`` runs in the daemon, where this session's commands
        run (``shell`` in its state); None when its tools have no ``run_shell``
        or the daemon predates the field."""
        return self._shell

    def sync(self) -> None:
        """Read the daemon's view: settings and the saved messages."""
        self._apply(self.daemon.state(self.id))
        self._reload()

    def _reload(self) -> None:
        self.state.history = list(self.daemon.get(self.id).get("messages") or [])

    def warm(self) -> None:
        """The daemon warms the session's prompt (SessionRuntime.warm); best
        effort, as there: a failure costs only the time it would have saved."""
        with suppress(XlrError):
            self.daemon.warm(self.id)

    def switch_model(self, requested: str) -> ModelSwitch:
        previous = self.state.model
        try:
            remote = self.daemon.update(self.id, model=requested)
        except DaemonError as exc:
            return ModelSwitch(previous, previous, error=f"{exc} (model unchanged)")
        switch = remote.get("switch") or {}
        if not switch.get("ok"):
            return ModelSwitch(previous, previous, error=str(switch.get("error")))
        self._apply(remote)
        self.context_reported = None
        self.state.full_noted = False
        return ModelSwitch(
            self.state.model,
            switch.get("previous"),
            notes=tuple(switch.get("notes") or ()),
            warnings=tuple(switch.get("warnings") or ()),
        )

    def set_tools(self, profile: str) -> None:
        cwd = str(self.state.cwd) if self.state.cwd is not None else None
        self._apply(self.daemon.update(self.id, tools=profile, cwd=cwd))

    def set_language(self, code: str | None) -> None:
        self._apply(self.daemon.update(self.id, language=code))

    def set_show_thinking(self, show: bool) -> None:
        self._apply(self.daemon.update(self.id, show_thinking=show))

    def check_current(self) -> None:
        """The daemon checks the file itself before every turn."""

    def clear(self) -> None:
        self._apply(self.daemon.clear(self.id))
        self.state.history = []
        self.state.full_noted = False
        self.last_usage = None
        self.context_reported = None

    def compact(self, *, trim: bool) -> Compacted:
        try:
            done = self.daemon.compact(self.id, trim=trim)
        except DaemonError as exc:
            if exc.code == codes.NOT_COMPACTED:
                raise NotCompacted(str(exc)) from exc
            raise
        self._reload()
        self.state.full_noted = False
        self.context_reported = None
        return Compacted(done["before"], done["after"], done.get("summary"))

    def newly_full(self) -> bool:
        """The daemon's word from the last ``done`` first, else the same rule
        as in-process."""
        if self._full:
            self._full = False
            self.state.full_noted = True  # said once, as in-process
            return True
        return super().newly_full()

    # -- turns ----------------------------------------------------------------

    def _events(self) -> Iterator[Event]:
        """The turn's events, resumed after a dropped stream (Last-Event-ID)."""
        last: str | None = None
        drops = 0
        while True:
            try:
                for event_id, event in self.daemon.events(self.id, last):
                    last = event_id or last
                    drops = 0  # flowing again
                    yield event
                    if event.get("type") in END:
                        return
                return
            except StreamLost:
                drops += 1
                if drops > RECONNECTS:
                    raise XlrError("Lost the local daemon's event stream.") from None
                time.sleep(min(2.0, 0.2 * drops))

    def _cancel(self) -> None:
        # It may have ended meanwhile (409 no_turn), or the daemon may be gone.
        with suppress(XlrError):
            self.daemon.cancel(self.id)

    @contextmanager
    def _forward_cancel(self, cancel: CancelToken | None) -> Iterator[None]:
        """A quiet daemon sends no turn events while waiting on the model or a tool.
        Forward a background caller's cancellation even while the reader is blocked."""
        if cancel is None:
            yield
            return
        finished = threading.Event()

        def watch() -> None:
            while not finished.is_set():
                if cancel.cancelled:
                    self._cancel()
                    return
                finished.wait(0.1)

        watcher = threading.Thread(target=watch, name="xlr-forward-cancel", daemon=True)
        watcher.start()
        try:
            yield
        finally:
            finished.set()
            watcher.join()  # no late cancel can reach the next turn

    def _wait_end(self) -> None:
        """After Ctrl+C: cancel on the daemon and read until it says the turn
        ended, so the next message is not refused. A second Ctrl+C gives up."""
        self._cancel()
        try:
            for event in self._events():
                if event.get("type") in END:
                    return
        except (KeyboardInterrupt, XlrError):
            return

    def _run(
        self,
        line: str,
        on_text: Callable[[StreamEvent], None] | None,
        on_event: Callable[[AgentEvent], None] | None,
        approve: Callable[[ApprovalRequest], bool | Decision] | None,
        cancel: CancelToken | None,
        limits: TurnLimits | None = None,
    ) -> Event:
        self._post(line, cancel, limits)
        ask = approve or self.approve
        end: Event = {}
        answered: set[str] = set()
        try:
            with self._forward_cancel(cancel):
                end = self._read(on_text, on_event, ask, cancel, answered)
        except (KeyboardInterrupt, TurnCancelled):
            self._wait_end()
            raise
        if end.get("type") == "cancelled":
            raise TurnCancelled()
        if end.get("type") == "error" and end.get("code") == codes.QUEUE_TIMEOUT:
            raise ApiBusyError(str(end.get("message")))  # exit 4, as a busy console
        if end.get("type") == "error" or not end:
            raise XlrError(str(end.get("message") or "The turn ended without an answer."))
        self._reload()
        self._full = bool(end.get("full"))
        return end

    def _post(self, line: str, cancel: CancelToken | None, limits: TurnLimits | None) -> None:
        # A turn just cancelled (or a /compact interrupted here) may still be
        # finishing on the daemon: wait for it a little instead of refusing.
        deadline = time.monotonic() + POST_WAIT_S
        while True:
            if cancel is not None:
                cancel.check()
            try:
                self.daemon.post(self.id, line, **(limits.fields() if limits else {}))
                return
            except DaemonError as exc:
                if exc.code == codes.TURN_RUNNING and time.monotonic() < deadline:
                    time.sleep(0.25)
                    continue
                if exc.code == codes.BUSY and exc.fields.get("queue_full"):
                    raise XlrError(
                        f"The console queue is full ({MAX_WAITING_TURNS} waiting). "
                        "Try again in a moment."
                    ) from exc
                if exc.code == codes.BUSY:
                    raise XlrError(f"{exc} Try again in a moment.") from exc
                raise

    def _read(
        self,
        on_text: Callable[[StreamEvent], None] | None,
        on_event: Callable[[AgentEvent], None] | None,
        ask: Callable[[ApprovalRequest], bool | Decision] | None,
        cancel: CancelToken | None,
        answered: set[str],
    ) -> Event:
        end: Event = {}
        for event in self._events():
            kind = event.get("type")
            if kind == "text" and on_text is not None:
                on_text(StreamEvent(text=str(event.get("text", ""))))
            elif kind == "reasoning" and on_text is not None:
                on_text(StreamEvent(reasoning=str(event.get("text", ""))))
            elif kind == "approval" and str(event.get("approval")) not in answered:
                request = ApprovalRequest(
                    str(event.get("tool")),
                    str(event.get("target")),
                    str(event.get("summary")),
                    write_workspace=event.get("write_workspace"),
                )
                if cancel is not None and cancel.cancelled:
                    continue  # the daemon resolves the pending approval on cancel
                reason = None
                answer = ask(request) if ask is not None else False  # Ctrl+C: see _run
                if cancel is not None and cancel.cancelled:
                    continue
                allowed = answer.allowed if isinstance(answer, Decision) else bool(answer)
                if ask is None:  # the same words as without a terminal in-process
                    reason = "needs approval, but there is no interactive terminal"
                elif isinstance(answer, Decision) and not answer.allowed:
                    reason = answer.reason
                answered.add(str(event["approval"]))  # a reconnect may send it again
                try:
                    self.daemon.answer(self.id, str(event["approval"]), allowed, reason)
                except DaemonError as exc:
                    if exc.code != codes.APPROVAL_RESOLVED:  # it timed out meanwhile
                        raise
            elif kind in END:
                end = event
            elif kind == "queue":
                show = on_event or self.on_queue
                ahead = event.get("ahead")
                if show is not None and isinstance(ahead, int):
                    show(AgentEvent("queue", "", {"ahead": ahead}))
            elif (known := event_kind(kind)) is not None and on_event is not None:
                data = {k: v for k, v in event.items() if k not in ("type", "message")}
                on_event(AgentEvent(known, str(event.get("message", "")), data))
        return end

    def agent_turn(
        self,
        line: str,
        *,
        on_progress: Callable[[RequestProgress], None] | None = None,
        on_delta: Callable[[StreamEvent], None] | None = None,
        on_stream_rejected: Callable[[], None] | None = None,
        on_answer: Callable[[str], None] | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        cancel: CancelToken | None = None,
        approve: Callable[[ApprovalRequest], bool | Decision] | None = None,
        limits: TurnLimits | None = None,
    ) -> AgentResult:
        end = self._run(line, on_delta, on_event, approve, cancel, limits)
        result = turn_end.agent_result(end, model=self.state.model, history=self.state.history)
        if on_answer is not None:
            on_answer(result.final)
        answered = result.stopped in REPLIED  # as SessionRuntime.agent_turn
        if answered:
            self.last_usage = result.model, result.usage
        self.note_context(result.last_usage if answered else None)
        return result

    def chat_turn(
        self,
        line: str,
        *,
        on_event: Callable[[StreamEvent], None] | None = None,
        on_progress: Callable[[RequestProgress], None] | None = None,
        on_end: Callable[[bool], None] | None = None,
        cancel: CancelToken | None = None,
    ) -> ChatReply:
        complete = False
        try:
            end = self._run(line, on_event, None, None, cancel)
            complete = True
        finally:
            if on_end is not None:
                on_end(complete)
        reply = turn_end.chat_reply(end, model=self.state.model, budget=self.state.max_tokens)
        self.last_usage = reply.model, reply.usage
        self.note_context(reply.usage)
        return reply

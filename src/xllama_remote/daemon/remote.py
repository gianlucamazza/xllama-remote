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
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

from xllama_remote.api.client import RequestProgress, XllamaClient
from xllama_remote.api.errors import XlrError
from xllama_remote.api.wire import ModelInfo, StreamEvent
from xllama_remote.daemon.client import DaemonClient, DaemonError, StreamLost
from xllama_remote.harness import model_choice
from xllama_remote.harness.agent import (
    REPLIED,
    STOPS,
    AgentEvent,
    AgentResult,
    StepTrace,
    Stopped,
    TurnLimits,
)
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.context import estimate_tokens, reply_reserve
from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import ModelProfile, reply_budget
from xllama_remote.harness.permissions import ApprovalRequest, Decision
from xllama_remote.harness.runtime import (
    REPLY_TOKENS,
    ChatReply,
    Compacted,
    ConversationState,
    ModelSwitch,
    NotCompacted,
)

S = TypeVar("S", bound=ConversationState)
Event = dict[str, Any]
RECONNECTS = 5  # event stream drops in a row resumed with Last-Event-ID before giving up
POST_WAIT_S = 15.0  # how long a message waits for a turn that is still ending
END = ("done", "error", "cancelled")


@dataclass(frozen=True)
class RemoteSession:
    id: str
    title: str = ""


class RemoteRuntime(Generic[S]):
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
        self.backend_kind = "openai"
        self._full = False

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

    def sync(self) -> None:
        """Read the daemon's view: settings and the saved messages."""
        self._apply(self.daemon.state(self.id))
        self._reload()

    def _reload(self) -> None:
        self.state.history = list(self.daemon.get(self.id).get("messages") or [])

    def warm(self) -> None:
        """The daemon warms the session's prompt (SessionRuntime.warm); best
        effort, as there: a failure costs only the time it would have saved."""
        try:
            self.daemon.warm(self.id)
        except XlrError:
            pass

    def apply_profile(self, prof: ModelProfile) -> None:
        st = self.state
        st.n_ctx, st.max_tools = prof.n_ctx, prof.max_tools
        st.max_tokens = reply_budget(REPLY_TOKENS, prof)
        st.reasoning = prof.reasoning
        st.sampling = prof.sampling

    def model_choices(self) -> list[ModelChoice]:
        listed = list(self.list_models()) if self.list_models is not None else []
        return model_choice.choices(listed, self.backend_kind)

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
            if exc.code == "not_compacted":
                raise NotCompacted(str(exc)) from exc
            raise
        self._reload()
        self.state.full_noted = False
        self.context_reported = None
        return Compacted(done["before"], done["after"], done.get("summary"))

    def context_tokens(self) -> tuple[int, bool]:
        if self.context_reported is not None:
            return self.context_reported, True
        st = self.state
        return (estimate_tokens(st.history) if st.history else 0), False

    def note_context(self, usage: dict[str, int] | None) -> None:
        prompt = (usage or {}).get("prompt_tokens")
        self.context_reported = (
            prompt + usage.get("completion_tokens", 0) if prompt and usage else None
        )

    def newly_full(self) -> bool:
        if self._full:
            self._full = False
            self.state.full_noted = True  # said once, as in-process
            return True
        st = self.state
        if st.full_noted or estimate_tokens(st.history) <= st.n_ctx - reply_reserve(st.max_tokens):
            return False
        st.full_noted = True
        return True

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
        try:
            self.daemon.cancel(self.id)
        except XlrError:
            pass  # it ended meanwhile (409 no_turn), or the daemon is gone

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
                if exc.code == "turn_running" and time.monotonic() < deadline:
                    time.sleep(0.25)
                    continue
                if exc.code == "busy":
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
                    if exc.code != "approval_resolved":  # it timed out meanwhile
                        raise
            elif kind in END:
                end = event
            elif kind not in ("turn", "approval_resolved") and on_event is not None:
                data = {k: v for k, v in event.items() if k not in ("type", "message")}
                on_event(AgentEvent(kind, str(event.get("message", "")), data))  # type: ignore[arg-type]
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
        final = str(end.get("final") or "")
        if on_answer is not None:
            on_answer(final)
        usage = dict(end.get("usage") or {})
        model = end.get("model") or self.state.model
        raw_stop = end.get("stopped")
        stopped: Stopped = raw_stop if raw_stop in STOPS else "error"
        answered = stopped in REPLIED  # as SessionRuntime.agent_turn
        if answered:
            self.last_usage = model, usage
        self.note_context(end.get("last_usage") if answered else None)
        return AgentResult(
            final,
            int(end.get("steps") or 0),
            stopped,
            self.state.history,
            [],
            usage,
            model,
            dict(end.get("last_usage") or {}),
            finish if isinstance(finish := end.get("finish_reason"), str) else None,
            [step for raw in end.get("trace") or [] if (step := StepTrace.from_dict(raw))],
        )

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
        usage = dict(end.get("usage") or {})
        model = end.get("model") or self.state.model
        self.last_usage = model, usage
        self.note_context(usage)
        return ChatReply(
            str(end.get("final") or ""),
            model,
            usage,
            end.get("finish_reason"),
            int(end.get("budget") or self.state.max_tokens),
        )

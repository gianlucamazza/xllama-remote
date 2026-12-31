# SPDX-License-Identifier: MIT
"""One conversation without a terminal: its state, model switch, turns and saving.

The REPL and ``xlr run`` drive a :class:`SessionRuntime`. A later process (the
local daemon, ADR 0001) can hold one per open conversation. Nothing here prints:
progress, tokens and agent events go to the callbacks the caller passes, and
problems come back as values (:class:`ModelSwitch`) or exceptions.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

from xllama_remote.api.client import RequestProgress, XllamaClient
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.api.sampling import Sampling
from xllama_remote.api.wire import ModelInfo, StreamEvent
from xllama_remote.harness import model_choice, sandbox
from xllama_remote.harness.agent import Agent, model_name
from xllama_remote.harness.agent_types import REPLIED, AgentEvent, AgentResult, TurnLimits
from xllama_remote.harness.cancel import CancelToken
from xllama_remote.harness.compaction import SUMMARY_TOKENS, CompactionError, compact, describe
from xllama_remote.harness.context import FitState, estimate_tokens, fit, reply_reserve
from xllama_remote.harness.environment import DEFAULT_PLACEMENT, Placement
from xllama_remote.harness.language import normalize
from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import (
    ModelProfile,
    backend_refuses_tools,
    reply_budget,
    thinking_limit,
)
from xllama_remote.harness.permissions import ApprovalRequest, Decision
from xllama_remote.harness.reasoning import ThinkSplitter
from xllama_remote.harness.sessions import Session
from xllama_remote.harness.tools.registry import profile_has
from xllama_remote.harness.turn import chat_turn, fit_chat, offered_tools

log = logging.getLogger(__name__)
Message = dict[str, Any]
REPLY_TOKENS = 512  # the reply budget before reply_budget() adjusts it per model


@dataclass
class ConversationState:
    """Turn settings and preferences shared by clients of a conversation."""

    model: str | None
    tools: str = "read"
    # What the system prompt calls the model (its profile's display name);
    # None until a profile is applied, then the id stands in.
    model_name: str | None = None
    max_tokens: int = 512
    history: list[Message] = field(default_factory=list)
    language: str | None = None
    cwd: Path | None = None
    max_tools: int = 6
    n_ctx: int = 2048
    reasoning_budget: bool = False
    reasoning: bool = False  # the model thinks before answering (reply budget, notes)
    # False when the backend reports that the model cannot call tools: its
    # turns offer none whatever the tool profile (models.backend_refuses_tools).
    model_calls_tools: bool = True
    # Where each turn's environment block goes for this model (its profile).
    environment: Placement = DEFAULT_PLACEMENT
    full_noted: bool = False  # "history no longer fits" said since the last compaction
    # The model profile's; unset fields are the backend's default.
    sampling: Sampling = field(default_factory=Sampling)
    show_thinking: bool = False
    # The context cut kept across turns, so the prompt cache keeps its prefix
    # (harness/context.py); a new one when the history is replaced.
    fit_state: FitState = field(default_factory=FitState)
    # The tool names the last turn offered, kept while they cover the request
    # (tool_retrieval.select); empty when the conversation starts afresh.
    offered: tuple[str, ...] = ()

    @property
    def agent(self) -> bool:
        return self.tools != "none"


@dataclass(frozen=True)
class ModelSwitch:
    """The outcome of :meth:`SessionRuntime.switch_model`.

    ``error`` is set when the model stayed as it was. ``notes`` and
    ``warnings`` are for the user, in the order they should be shown."""

    model: str | None
    previous: str | None
    error: str = ""
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.error


@dataclass(frozen=True)
class ChatReply:
    text: str
    model: str | None
    usage: dict[str, int]
    finish_reason: str | None
    budget: int  # the reply budget the request used (for the "hit max_tokens" note)


@dataclass(frozen=True)
class Compacted:
    before: str  # describe() of the history before and after
    after: str
    summary: str | None  # None for a trim, or when a summary would save nothing


class NotCompacted(Exception):
    """The summary request failed; the history is unchanged."""


S = TypeVar("S", bound=ConversationState)


class RuntimeBase(Generic[S]):
    """What :class:`SessionRuntime` and the daemon's ``RemoteRuntime`` compute
    the same way from the state they hold: the profile rule, the model picker
    rows and the context accounting."""

    state: S
    list_models: Callable[[], Sequence[ModelInfo]] | None
    list_catalog: Callable[[], model_choice.Downloadable] | None
    backend_kind: str
    context_reported: int | None

    def apply_profile(self, prof: ModelProfile) -> None:
        """Context, tools, reply budget, reasoning and sampling from a profile:
        one rule at startup and on a model switch."""
        st = self.state
        st.n_ctx, st.max_tools = prof.n_ctx, prof.max_tools
        st.max_tokens = reply_budget(REPLY_TOKENS, prof)
        st.reasoning = prof.reasoning
        st.reasoning_budget = prof.reasoning_budget
        st.sampling = prof.sampling
        st.model_name = model_name(prof, prof.id)
        st.model_calls_tools = not backend_refuses_tools(prof)
        st.environment = prof.environment

    def model_choices(self) -> tuple[list[ModelChoice], str | None]:
        """The models a switch can pick from ([] when the backend lists none),
        and a note when xllama offers nothing to download because it is too old."""
        listed = list(self.list_models()) if self.list_models is not None else []
        downloadable = self.list_catalog() if listed and self.list_catalog is not None else []
        rows = model_choice.choices(listed, self.backend_kind, downloadable)
        return rows, model_choice.catalogue_note(self.backend_kind, downloadable, bool(listed))

    def context_tokens(self) -> tuple[int, bool]:
        """Tokens the conversation takes, and whether the backend reported them.

        After a turn: that turn's prompt plus reply, as the backend counted them
        (system prompt, tool definitions and environment blocks included). Before
        the first one: the client-side estimate of the history, which leaves
        those out."""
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
        """True once when older turns start being left out of requests.

        With tools, the stable cut says so: it counts the system message and
        the tool schemas, which a history-only estimate leaves out (on
        lfm25-1.2b-instruct at n_ctx 2048 the schemas were about half the
        budget, and the warning came a turn after the cut). Plain chat fits
        without a kept cut, so the history estimate stands in."""
        st = self.state
        if st.full_noted:
            return False
        if st.agent:
            full = st.fit_state.dropped > 0
        else:
            full = estimate_tokens(st.history) > st.n_ctx - reply_reserve(st.max_tokens)
        if not full:
            return False
        st.full_noted = True
        return True


class SessionRuntime(RuntimeBase[S]):
    """A conversation's state and the only code that changes it.

    ``session`` is the writer (None: in memory). ``agent_factory`` builds the
    agent for one turn from the current state; ``approve`` answers the
    permission engine's questions, and without it a question is denied."""

    def __init__(
        self,
        client: XllamaClient,
        state: S,
        *,
        session: Session | None,
        agent_factory: Callable[[S], Agent],
        approve: Callable[[ApprovalRequest], bool | Decision] | None = None,
        save: bool = True,
    ) -> None:
        self.client = client
        self.state = state
        self.session = session if save else None
        self.agent_factory = agent_factory
        self.approve = approve
        self.profile_for: Callable[[str | None], ModelProfile] | None = None
        # The backend's model list (re-read: the active model changes) and
        # kind; None when the caller does not provide them (tests, scripts).
        self.list_models: Callable[[], Sequence[ModelInfo]] | None = None
        # xllama's downloadable catalogue (GET /api/catalog; None: the console
        # predates it); None here when the caller does not provide it.
        self.list_catalog: Callable[[], model_choice.Downloadable] | None = None
        self.backend_kind = "openai"
        # ``[agent] sandbox`` as the agents of this conversation read it (each
        # turn: the config may change); None when the caller does not say.
        self.sandbox_mode: Callable[[], sandbox.SandboxMode] | None = None
        self.last_usage: tuple[str | None, dict[str, int]] | None = None
        # Context in use as the backend counted it: the last request's prompt +
        # reply. None until a turn completes, and after clear, compaction or a
        # turn that stopped early (the history changed without a count).
        self.context_reported: int | None = None
        # Prompt warm-up (:meth:`warm`): off unless the caller has idle time to
        # spend, i.e. an interactive conversation. ``warm_setup`` runs on the
        # warm-up's thread first and returns False to skip it (the daemon binds
        # the thread to the session in its gate, or skips when the gate is held).
        self.warm_enabled = False
        self.warm_setup: Callable[[], bool] | None = None
        self._warming: threading.Thread | None = None
        self._warm_lock = threading.Lock()
        self._warm_running = False  # under _warm_lock, like _warm_again
        self._warm_again = False  # asked for while one ran: the state has changed since
        if session:
            state.history = list(session.messages)
            if session.language is not None:
                state.language = normalize(session.language)
            state.show_thinking = session.show_thinking

    def shell_confinement(self) -> sandbox.Confinement | None:
        """How ``run_shell`` runs for this conversation's turns in this process.

        None when its tools have no ``run_shell`` (the profile, or a model
        that calls none), or when the caller does not say (tests, scripts).
        A config the agent could not read refuses the command, so it says so."""
        st = self.state
        if self.sandbox_mode is None or not st.model_calls_tools:
            return None
        if not profile_has(st.tools, "run_shell"):
            return None
        try:
            mode = self.sandbox_mode()
        except ConfigError as exc:
            return sandbox.Confinement(False, str(exc), refused=True)
        return sandbox.confinement(mode)

    # -- model and settings ------------------------------------------------

    def switch_model(self, requested: str) -> ModelSwitch:
        """The only way a conversation changes model (``harness/model_choice`` rules).

        On any problem the model stays as it was. On success every piece of
        state that depends on the model follows it, and the session records it
        so clear, compaction and resume keep it."""
        st = self.state
        previous = st.model
        listed = self.list_models() if self.list_models is not None else None
        verdict = model_choice.validate(requested, listed, self.backend_kind, self.list_catalog)
        if not verdict.ok or verdict.model is None:
            return ModelSwitch(previous, previous, error=f"{verdict.note} (model unchanged)")
        model = verdict.model
        prof = None
        if self.profile_for is not None:
            try:
                prof = self.profile_for(model)
            except XlrError as exc:  # e.g. a bad [models."<id>"] override
                return ModelSwitch(previous, previous, error=f"{exc} (model unchanged)")
        if self.session:
            try:  # first: if the header cannot be written, nothing has changed
                self.session.set_model(model)
            except XlrError as exc:
                return ModelSwitch(previous, previous, error=f"{exc} (model unchanged)")
        if prof is not None:
            self.apply_profile(prof)
        else:
            st.model_name = None  # the new model's id stands in, never the old name
        st.model = model
        st.full_noted = False
        if model != previous:
            st.fit_state = FitState()  # another window and an empty cache: cut afresh
        self.context_reported = None  # the old model's count says nothing now
        notes = [verdict.note] if verdict.note else []
        resident = any(m.id == model and m.active for m in listed or ())
        if self.backend_kind == "xllama" and model != previous and not resident:
            notes.append(
                "the console loads it now; the first reply takes longer and "
                "the cached prompt is rebuilt"
            )
        warnings = []
        if prof is not None and st.agent and not prof.tools:
            if backend_refuses_tools(prof):
                # The backend says so: its turns run without tools (make_agent).
                warnings.append(
                    f"the backend reports that {model} cannot call tools: replies come "
                    "without tools; /model to switch to a model that can"
                )
            else:
                warnings.append(
                    f"{model} is not known to support tool calls: /tools none for plain "
                    f'chat, or set [models."{model}"] tools = true if it does'
                )
        return ModelSwitch(model, previous, notes=tuple(notes), warnings=tuple(warnings))

    def set_tools(self, profile: str) -> None:
        if self.session:
            self.session.set_header(tools=profile)
        self.state.tools = profile

    def set_language(self, code: str | None) -> None:
        if self.session:
            self.session.set_header(language=code or "auto")
        self.state.language = normalize(code)

    def set_show_thinking(self, show: bool) -> None:
        if self.session:
            self.session.set_header(show_thinking=show)
        self.state.show_thinking = show

    # -- prompt warm-up ----------------------------------------------------

    def warm(self) -> None:
        """Start evaluating the opening of the next turn on the console, in the
        background: the system message, tool schemas and history that turn will
        send, so it reuses them as a cached prefix instead of prefilling them.

        On the console that prefill is most of a first reply's wait. Only for
        xllama, never a paid backend; one at a time. The next console request
        of this conversation waits for it (:meth:`_await_warm`), so the two
        never compete for the single compute slot. Failures are dropped: a
        warm-up only saves time, and the turn still sends everything.

        Asked for while one runs (a ``/model`` right after start), it runs again
        once that one ends, with the state as it is then."""
        if not self.warm_enabled or self.backend_kind != "xllama":
            return
        with self._warm_lock:
            if self._warm_running:
                self._warm_again = True
                return
            self._warm_running = True

        def work() -> None:
            while True:
                self._warm_once()
                with self._warm_lock:
                    if not self._warm_again:
                        self._warm_running = False
                        return
                    self._warm_again = False

        self._warming = threading.Thread(target=work, name="xlr-warm", daemon=True)
        self._warming.start()

    def _warm_once(self) -> None:
        if self.warm_setup is not None and not self.warm_setup():
            return
        st = self.state
        history = list(st.history)
        try:
            if st.agent:
                agent = self.agent_factory(st)
                # A copy: the warm-up fits the history as it was, and must not
                # move the cut a running turn or a /clear is working with.
                agent.fit_state = replace(st.fit_state)
                agent.tools = offered_tools(
                    agent.tools, "", max_tools=st.max_tools, history=history, previous=st.offered
                )
                agent.warm(history, language=st.language)
            else:
                built, _ = chat_turn(
                    history,
                    "",
                    language=st.language,
                    placement=st.environment,
                    model=st.model_name or st.model,
                )
                messages, _ = fit_chat(
                    built, n_ctx=st.n_ctx, max_tokens=st.max_tokens, reasoning=st.reasoning
                )
                self.client.warm(messages[:-1], model=st.model, sampling=st.sampling)
        except Exception:  # never the user's problem: the turn sends it all anyway
            log.debug("prompt warm-up failed", exc_info=True)

    def _await_warm(self, cancel: CancelToken | None) -> None:
        """Wait for a warm-up still running: it is evaluating this request's
        own prefix, and the console serves one request at a time."""
        warming = self._warming
        while warming is not None and warming.is_alive():
            if cancel is not None:
                cancel.check()
            warming.join(0.25)

    # -- history -----------------------------------------------------------

    def check_current(self) -> None:
        """Raise if another process changed the saved session since it was read."""
        if self.session:
            self.session.check_current()

    def clear(self) -> None:
        if self.session:
            self.session.rewrite([])
        self.state.history = []
        self.state.fit_state = FitState()
        self.state.offered = ()
        self.state.full_noted = False
        self.last_usage = None
        self.context_reported = None

    def compact(self, *, trim: bool) -> Compacted:
        """Summarize older turns (or drop them with ``trim``) and save the result.

        Raises :class:`NotCompacted` when the summary request fails."""
        st = self.state
        before = describe(st.history)
        self.check_current()
        self._await_warm(None)
        summary = None
        if trim:
            history = fit(st.history, n_ctx=st.n_ctx // 2, reserve=0, keep_tool_results=1)
        else:
            try:
                done = compact(
                    self.client,
                    st.history,
                    model=st.model,
                    n_ctx=st.n_ctx,
                    max_tokens=max(SUMMARY_TOKENS, st.max_tokens),
                    sampling=st.sampling,
                    language=st.language,
                )
            except (CompactionError, XlrError) as exc:
                raise NotCompacted(str(exc)) from exc
            history, summary = done.messages, done.summary
        if self.session:
            self.session.rewrite(history)
        st.history = history
        st.fit_state = FitState()
        st.full_noted = False
        self.context_reported = None  # until the next turn is counted
        return Compacted(before, describe(st.history), summary)

    def _save(self, messages: list[Message], model: str | None) -> None:
        if self.session:
            try:
                self.session.extend(messages, model=model)
            except (XlrError, KeyboardInterrupt) as exc:
                detail = str(exc) or "interrupted"
                raise XlrError(f"Turn not saved or added to the conversation: {detail}") from exc

    # -- turns -------------------------------------------------------------

    def agent_turn(
        self,
        line: str,
        *,
        check_workspace: Callable[[], None] | None = None,
        on_progress: Callable[[RequestProgress], None] | None = None,
        on_delta: Callable[[StreamEvent], None] | None = None,
        on_stream_rejected: Callable[[], None] | None = None,
        on_answer: Callable[[str], None] | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        cancel: CancelToken | None = None,
        approve: Callable[[ApprovalRequest], bool | Decision] | None = None,
        limits: TurnLimits | None = None,
    ) -> AgentResult:
        """One agent turn. ``on_answer`` sees the final text before it is saved,
        so it is shown even if saving fails. A ``cancel`` raises TurnCancelled
        and saves nothing. ``limits`` apply to this turn only."""
        st = self.state
        self.check_current()
        agent = self.agent_factory(st)
        agent.fit_state = st.fit_state
        if limits is not None:
            agent.limit(limits)
        agent.cancel = cancel
        agent.check_workspace = check_workspace
        if on_event is not None:
            agent.on_event = on_event
        if approve is not None or self.approve is not None:
            agent.permissions.approve = approve or self.approve  # this turn's, if given
        if on_progress is not None:
            agent.on_progress = on_progress
        if on_delta is not None:
            agent.on_delta = on_delta
        if on_stream_rejected is not None:
            agent.on_stream_rejected = on_stream_rejected
        agent.tools = offered_tools(
            agent.tools, line, max_tools=st.max_tools, history=st.history, previous=st.offered
        )
        st.offered = tuple(t.name for t in agent.tools)
        self._await_warm(cancel)
        # A turn that is cancelled or fails saves nothing; neither does the cut
        # its requests grew, or later turns would leave out more than needed.
        started = replace(st.fit_state)
        try:
            result = agent.run(line, history=st.history, language=st.language)
            if cancel is not None:
                cancel.check()  # the answer arrived, but the caller no longer wants it
            if on_answer is not None:
                on_answer(result.final)
                if cancel is not None:
                    cancel.check()
            model = result.model or st.model
            self._save(result.new_messages, model)
        except BaseException:
            st.fit_state = started
            raise
        st.history = [*st.history, *result.new_messages]  # as saved: no system message
        # A truncated turn is saved too, and its usage still measures the context.
        answered = result.stopped in REPLIED
        if answered:
            self.last_usage = model, result.usage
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
        system: str | None = None,
    ) -> ChatReply:
        """One plain-chat turn, streamed. ``on_event`` gets each piece with text
        or reasoning; ``on_end(complete)`` runs when the stream ends, also on an
        error, before anything is saved. Nothing is saved when the stream fails.
        ``system`` replaces the system message for this request (``xlr run
        --system``)."""
        st = self.state
        self.check_current()
        self._await_warm(cancel)
        built, added = chat_turn(
            st.history,
            line,
            language=st.language,
            placement=st.environment,
            model=st.model_name or st.model,
        )
        if system:
            built[0] = {"role": "system", "content": system}
        messages, budget = fit_chat(
            built, n_ctx=st.n_ctx, max_tokens=st.max_tokens, reasoning=st.reasoning
        )
        splitter = ThinkSplitter()
        pieces: list[str] = []
        finish = None
        model = st.model
        usage: dict[str, int] = {}
        complete = False
        try:
            if cancel is not None:
                cancel.check()
            stream = self.client.stream(
                messages,
                model=st.model,
                max_tokens=budget,
                reasoning_budget_tokens=thinking_limit(budget, st.reasoning_budget),
                sampling=st.sampling,
                on_progress=on_progress,
                check=cancel.check if cancel is not None else None,
            )
            with closing(stream) as events:
                for event in events:
                    if event.text:
                        pieces += [t for thinking, t in splitter.feed(event.text) if not thinking]
                    if on_event is not None and (event.reasoning or event.text):
                        on_event(event)
                    finish = event.finish_reason or finish
                    model = event.model or model
                    usage = event.usage or usage
            complete = True
        finally:
            pieces += [t for thinking, t in splitter.flush() if not thinking]
            if on_end is not None:
                on_end(complete)
        if cancel is not None:
            cancel.check()
        text = "".join(pieces).strip()
        reply = {"role": "assistant", "content": text}
        self._save([*added, reply], model)
        st.history += [*added, reply]
        self.last_usage = model, usage
        self.note_context(usage)
        return ChatReply(text, model, usage, finish, budget)


class SessionLike(Protocol):
    @property
    def id(self) -> str: ...


class Runtime(Protocol[S]):
    """What the REPL drives: a :class:`SessionRuntime` in this process, or a
    client of the local daemon's session (``daemon/remote.RemoteRuntime``)."""

    state: S
    last_usage: tuple[str | None, dict[str, int]] | None
    context_reported: int | None
    profile_for: Callable[[str | None], ModelProfile] | None
    list_models: Callable[[], Sequence[ModelInfo]] | None
    list_catalog: Callable[[], model_choice.Downloadable] | None
    backend_kind: str

    @property
    def client(self) -> XllamaClient | None: ...

    @property
    def session(self) -> SessionLike | None: ...

    def apply_profile(self, prof: ModelProfile) -> None: ...
    def model_choices(self) -> tuple[list[ModelChoice], str | None]: ...
    def switch_model(self, requested: str) -> ModelSwitch: ...
    def set_tools(self, profile: str) -> None: ...
    def set_language(self, code: str | None) -> None: ...
    def set_show_thinking(self, show: bool) -> None: ...
    def check_current(self) -> None: ...
    def clear(self) -> None: ...
    def compact(self, *, trim: bool) -> Compacted: ...
    def context_tokens(self) -> tuple[int, bool]: ...
    def shell_confinement(self) -> sandbox.Confinement | None: ...
    def note_context(self, usage: dict[str, int] | None) -> None: ...
    def newly_full(self) -> bool: ...
    def warm(self) -> None: ...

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
    ) -> AgentResult: ...

    def chat_turn(
        self,
        line: str,
        *,
        on_event: Callable[[StreamEvent], None] | None = None,
        on_progress: Callable[[RequestProgress], None] | None = None,
        on_end: Callable[[bool], None] | None = None,
        cancel: CancelToken | None = None,
    ) -> ChatReply: ...

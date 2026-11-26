# SPDX-License-Identifier: MIT
"""Interactive multi-turn session. ``/tools none`` is plain chat; any other
profile lets the model use tools on this PC.

Every turn is still one HTTP request with the whole (fitted) history: the
server is stateless. Slash commands are handled locally.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import XlrError
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.compaction import SUMMARY_TOKENS, CompactionError, compact, describe
from xllama_remote.harness.context import estimate_tokens, fit, reply_reserve
from xllama_remote.harness.language import NAMES, normalize
from xllama_remote.harness.models import empty_reply_note, reply_budget
from xllama_remote.harness.reasoning import ThinkSplitter
from xllama_remote.harness.sessions import Session
from xllama_remote.harness.tools.registry import known_profile
from xllama_remote.harness.turn import chat_turn, fit_chat, offered_tools

Message = dict[str, Any]

HELP = """\
/help              this list
/model ID          switch model
/tools PROFILE     none (plain chat), read, edit, shell, web, all (auto = all)
/compact           summarize older turns into one message (the model writes it)
/compact trim      drop old tool results and turns instead (no request)
/lang CODE|auto    reply language (it, en, es…); auto = the model mirrors you
/thinking on|off   show the reasoning of thinking models (hidden by default)
/clear             forget the conversation
/exit              quit (Ctrl-D works too)"""


@dataclass
class ReplState:
    model: str | None
    tools: str = "read"
    max_tokens: int = 512
    history: list[Message] = field(default_factory=list)
    language: str | None = None
    cwd: Path | None = None
    max_tools: int = 6
    show_thinking: bool = False
    n_ctx: int = 2048
    reasoning: bool = False  # the model thinks before answering (reply budget, notes)
    full_noted: bool = False  # "history no longer fits" said since the last compaction

    @property
    def agent(self) -> bool:
        return self.tools != "none"


class Repl:
    def __init__(
        self,
        client: XllamaClient,
        state: ReplState,
        *,
        session: Session | None,
        agent_factory: Callable[[ReplState], Agent],
        input_fn: Callable[[str], str] = input,
        out: TextIO,
        err: TextIO,
    ) -> None:
        self.client = client
        self.state = state
        self.session = session
        self.agent_factory = agent_factory
        self.input_fn = input_fn
        self.out = out
        self.err = err
        self.profile_for: Callable[[str | None], Any] | None = None
        self.on_language: Callable[[str | None], None] | None = None
        if session:
            state.history = list(session.messages)

    def _say(self, text: str, *, to_err: bool = False) -> None:
        stream = self.err if to_err else self.out
        stream.write(text + "\n")
        stream.flush()

    def _persist(self, messages: list[Message]) -> None:
        if self.session:
            self.session.extend(messages)

    def run(self) -> None:
        mode = "agent" if self.state.agent else "chat"
        self._say(
            f"xlr {mode} · model {self.state.model or 'console default'} · /help", to_err=True
        )
        while True:
            try:
                line = self.input_fn("xlr> ").strip()
            except (EOFError, KeyboardInterrupt):
                self._say("", to_err=True)
                return
            if not line:
                continue
            if line.startswith("/"):
                if self._command(line) == "exit":
                    return
                continue
            try:
                self._turn(line)
            except XlrError as exc:
                self._say(f"error: {exc}", to_err=True)
            except KeyboardInterrupt:
                self._say("[interrupted]", to_err=True)

    def _command(self, line: str) -> str | None:
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        st = self.state
        if cmd in ("/exit", "/quit"):
            return "exit"
        if cmd == "/help":
            self._say(HELP)
        elif cmd == "/model" and arg:
            if self.profile_for is not None:
                try:
                    prof = self.profile_for(arg)
                except XlrError as exc:  # e.g. a bad [models."<id>"] override
                    self._say(f"error: {exc} (model unchanged)", to_err=True)
                    return None
                st.n_ctx, st.max_tools = prof.n_ctx, prof.max_tools
                st.max_tokens = reply_budget(512, prof)
                st.reasoning = prof.reasoning
            st.model = arg
            self._say(f"model: {arg}", to_err=True)
        elif cmd == "/tools" and known_profile(arg):
            st.tools = arg
            self._say(f"tools: {arg}", to_err=True)
        elif cmd == "/lang":
            st.language = normalize(arg) if arg not in ("", "auto", "off") else None
            shown = NAMES.get(st.language or "", st.language) or "auto (the model mirrors you)"
            self._say(f"reply language: {shown}", to_err=True)
            if self.on_language is not None:
                self.on_language(st.language)
        elif cmd == "/thinking" and arg in ("on", "off"):
            st.show_thinking = arg == "on"
            self._say(f"thinking: {'shown' if st.show_thinking else 'hidden'}", to_err=True)
        elif cmd == "/clear":
            st.history = []
            if self.session:
                self.session.rewrite([])
            self._say("history cleared", to_err=True)
        elif cmd == "/compact" and arg in ("", "trim"):
            self._compact(trim=arg == "trim")
        else:
            self._say(f"unknown or incomplete command: {line} (try /help)", to_err=True)
        return None

    def _compact(self, *, trim: bool) -> None:
        st = self.state
        before = describe(st.history)
        if trim:
            st.history = fit(st.history, n_ctx=st.n_ctx // 2, reserve=0, keep_tool_results=1)
        else:
            self._say("summarizing older turns…", to_err=True)
            try:
                done = compact(
                    self.client,
                    st.history,
                    model=st.model,
                    n_ctx=st.n_ctx,
                    max_tokens=max(SUMMARY_TOKENS, st.max_tokens),
                    language=st.language,
                )
            except (CompactionError, XlrError) as exc:
                self._say(f"not compacted: {exc}", to_err=True)
                return
            st.history = done.messages
            self._say(done.summary, to_err=True)
        if self.session:
            self.session.rewrite(st.history)
        st.full_noted = False
        self._say(f"history: {before} → {describe(st.history)}", to_err=True)

    def _note_if_full(self) -> None:
        """Say once when older turns start being left out of requests."""
        st = self.state
        budget = st.n_ctx - reply_reserve(st.max_tokens)
        if st.full_noted or estimate_tokens(st.history) <= budget:
            return
        st.full_noted = True
        self._say(
            f"note: the history no longer fits {st.n_ctx} tokens, so older turns are left out "
            "of requests; /compact summarizes them.",
            to_err=True,
        )

    def _turn(self, line: str) -> None:
        self._answer(line)
        self._note_if_full()

    def _answer(self, line: str) -> None:
        st = self.state
        if st.agent:
            agent = self.agent_factory(st)
            agent.tools = offered_tools(agent.tools, line, max_tools=st.max_tools)
            result = agent.run(line, history=st.history, language=st.language)
            st.history = result.messages
            self._persist(result.new_messages)
            self._say(result.final)
            return
        built, added = chat_turn(st.history, line, language=st.language, cwd=st.cwd)
        messages, budget = fit_chat(
            built,
            n_ctx=st.n_ctx,
            max_tokens=st.max_tokens,
            reasoning=st.reasoning,
        )
        pieces: list[str] = []
        finish = None
        splitter = ThinkSplitter()
        noted = False

        def show(parts: list[tuple[bool, str]]) -> None:
            nonlocal noted
            for thinking, text in parts:
                if thinking:
                    if st.show_thinking:
                        self.err.write(text)
                        self.err.flush()
                    elif not noted:
                        self._say("(thinking…)", to_err=True)
                        noted = True
                    continue
                pieces.append(text)
                self.out.write(text)
                self.out.flush()

        for event in self.client.stream(messages, model=st.model, max_tokens=budget):
            if event.reasoning:
                show([(True, event.reasoning)])
            if event.text:
                show(splitter.feed(event.text))
            finish = event.finish_reason or finish
        show(splitter.flush())
        self.out.write("\n")
        reply = {"role": "assistant", "content": "".join(pieces).strip()}
        st.history += [*added, reply]
        self._persist([*added, reply])
        if finish == "length":
            text = reply["content"]
            note = (
                "[reply hit max_tokens]"
                if text
                else empty_reply_note(budget, reasoning=st.reasoning)
            )
            self._say(note, to_err=True)

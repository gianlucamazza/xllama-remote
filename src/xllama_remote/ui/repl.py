# SPDX-License-Identifier: MIT
"""Interactive multi-turn chat, with an optional agent mode.

Every turn is still one HTTP request with the whole (fitted) history: the
server is stateless. Slash commands are handled locally.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TextIO

from xllama_remote.api import catalog
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import XlrError
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.context import fit, plain_messages, reply_reserve
from xllama_remote.harness.sessions import Session
from xllama_remote.harness.tools import PROFILES

Message = dict[str, Any]

HELP = """\
/help              this list
/model ID          switch model
/tools PROFILE     agent tools: none, read, edit, shell, all
/agent on|off      run tools on the PC for each turn
/compact           shrink the history to fit the model context
/clear             forget the conversation
/exit              quit (Ctrl-D works too)"""


@dataclass
class ReplState:
    model: str | None
    tools: str = "read"
    agent: bool = False
    max_tokens: int = 512
    history: list[Message] = field(default_factory=list)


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
            st.model = arg
            self._say(f"model: {arg}", to_err=True)
        elif cmd == "/tools" and arg in PROFILES:
            st.tools = arg
            self._say(f"tools: {arg}", to_err=True)
        elif cmd == "/agent" and arg in ("on", "off"):
            st.agent = arg == "on"
            self._say(f"agent: {arg}", to_err=True)
        elif cmd == "/clear":
            st.history = []
            if self.session:
                self.session.rewrite([])
            self._say("history cleared", to_err=True)
        elif cmd == "/compact":
            before = len(st.history)
            st.history = fit(
                st.history,
                n_ctx=catalog.n_ctx(st.model) // 2,
                reserve=0,
                keep_tool_results=1,
            )
            if self.session:
                self.session.rewrite(st.history)
            self._say(f"history: {before} → {len(st.history)} messages", to_err=True)
        else:
            self._say(f"unknown or incomplete command: {line} (try /help)", to_err=True)
        return None

    def _turn(self, line: str) -> None:
        st = self.state
        if st.agent:
            result = self.agent_factory(st).run(line, history=st.history)
            st.history = result.messages
            self._persist(result.new_messages)
            self._say(result.final)
            return
        user = {"role": "user", "content": line}
        messages = fit(
            plain_messages(st.history) + [user],
            n_ctx=catalog.n_ctx(st.model),
            reserve=reply_reserve(st.max_tokens),
        )
        pieces: list[str] = []
        finish = None
        for event in self.client.stream(messages, model=st.model, max_tokens=st.max_tokens):
            if event.text:
                pieces.append(event.text)
                self.out.write(event.text)
                self.out.flush()
            finish = event.finish_reason or finish
        self.out.write("\n")
        reply = {"role": "assistant", "content": "".join(pieces)}
        st.history += [user, reply]
        self._persist([user, reply])
        if finish == "length":
            self._say("[reply hit max_tokens]", to_err=True)

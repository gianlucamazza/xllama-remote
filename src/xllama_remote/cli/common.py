# SPDX-License-Identifier: MIT
"""Shared CLI state and helpers."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

import typer

from xllama_remote.api import config as cfgmod
from xllama_remote.api.client import RetryPolicy, XllamaClient
from xllama_remote.api.config import ResolvedConfig
from xllama_remote.api.errors import XlrError
from xllama_remote.harness.hooks import HookSpec
from xllama_remote.harness.permissions import Mode, Permissions
from xllama_remote.harness.sessions import Session, SessionStore
from xllama_remote.ui import output


@dataclass
class State:
    base_url: str | None = None
    profile: str | None = None
    wait_s: float = 30.0
    verbose: bool = False
    _cfg: ResolvedConfig | None = field(default=None, repr=False)

    def cfg(self) -> ResolvedConfig:
        if self._cfg is None:
            try:
                self._cfg = cfgmod.resolve(self.base_url, self.profile)
            except XlrError as exc:
                fail(exc)
        return self._cfg

    def client(self) -> XllamaClient:
        def notice(attempt: int, delay: float) -> None:
            output.err().print(f"console busy, retrying in {delay:.1f}s (#{attempt})…")

        retry = RetryPolicy(enabled=self.wait_s > 0, budget_s=self.wait_s, on_retry=notice)
        return XllamaClient(self.cfg().base_url, retry=retry)

    def model(self, explicit: str | None) -> str | None:
        return explicit or self.cfg().model


def state(ctx: typer.Context) -> State:
    obj = ctx.find_root().obj
    if not isinstance(obj, State):
        obj = State()
        ctx.find_root().obj = obj
    return obj


def fail(exc: BaseException) -> NoReturn:
    output.err().print(str(exc), markup=False)
    code = exc.exit_code if isinstance(exc, XlrError) else 1
    raise typer.Exit(code=code) from exc


def read_prompt(parts: list[str] | str | None) -> str:
    """Join prompt words; a ``-`` word is replaced by stdin.

    With no words, stdin is the prompt (unless it is a terminal). Stdin is
    never read otherwise, so a script with an open but idle stdin never hangs
    and a ``while read`` loop keeps its remaining lines.
    """
    words = [parts] if isinstance(parts, str) else list(parts or [])
    wants_stdin = not words or "-" in words
    piped = ""
    if wants_stdin:
        if sys.stdin is None or output.is_tty(sys.stdin):
            if not words:
                fail(XlrError("Empty prompt. Pass text, or pipe input and use `-`."))
        else:
            piped = sys.stdin.read()
    text = "\n\n".join(piped if w == "-" else w for w in words) if words else piped
    if not text.strip():
        fail(XlrError("Empty prompt. Pass text, or pipe input and use `-`."))
    return text


def tty_approver() -> Any:
    """An approval callback on an interactive terminal, else None (deny)."""
    if not (output.is_tty(sys.stdin) and output.is_tty(sys.stderr)):
        return None

    def ask(summary: str) -> bool:
        output.err().print(f"\n[bold yellow]Allow?[/] {summary}", markup=True, highlight=False)
        return typer.confirm("Run it", default=False, err=True)

    return ask


def permissions(cwd: Path, mode: Mode) -> Permissions:
    agent_cfg = cfgmod.section("agent")
    allow = [s for s in agent_cfg.get("allow_shell", []) if isinstance(s, str)]
    deny = [s for s in agent_cfg.get("deny", []) if isinstance(s, str)]
    return Permissions(cwd=cwd, mode=mode, allow_shell=allow, deny=deny, ask=tty_approver())


def hook_specs() -> list[HookSpec]:
    return [h for h in (HookSpec.parse(raw) for raw in cfgmod.hooks()) if h is not None]


def open_session(
    store: SessionStore, *, cont: bool, cid: str | None, save: bool, model: str | None
) -> Session | None:
    try:
        if cid:
            return store.load(cid)
        if cont:
            latest = store.latest()
            if latest is None:
                fail(XlrError("No saved session to continue. Use --save to start one."))
            return latest
        if save:
            return store.create(model)
    except XlrError as exc:
        fail(exc)
    return None

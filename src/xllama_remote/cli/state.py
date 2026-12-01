# SPDX-License-Identifier: MIT
"""What every command shares: the resolved config and client (`State`), the
shared options, and how a failure exits."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, NoReturn

import httpx
import typer

from xllama_remote.api import backend as backend_mod
from xllama_remote.api import catalog
from xllama_remote.api import config as cfgmod
from xllama_remote.api.backend import Capability
from xllama_remote.api.client import RetryPolicy, XllamaClient
from xllama_remote.api.config import ResolvedConfig
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.api.wire import ModelInfo
from xllama_remote.harness import model_choice
from xllama_remote.harness import models as models_mod
from xllama_remote.harness.model_choice import Downloadable
from xllama_remote.harness.models import ModelProfile
from xllama_remote.harness.sessions import Session, SessionStore
from xllama_remote.ui import output


@dataclass
class State:
    base_url: str | None = None
    profile: str | None = None
    wait_s: float = 30.0
    verbose: bool = False
    _cfg: ResolvedConfig | None = field(default=None, repr=False)
    _backend: str | None = field(default=None, repr=False)
    _health_body: dict[str, Any] | None = field(default=None, repr=False)
    _models: list[ModelInfo] | None = field(default=None, repr=False)
    _profiles: dict[str | None, ModelProfile] = field(default_factory=dict, repr=False)

    def cfg(self) -> ResolvedConfig:
        if self._cfg is None:
            try:
                self._cfg = cfgmod.resolve(self.base_url, self.profile)
            except XlrError as exc:
                fail(exc)
        return self._cfg

    def client(self) -> XllamaClient:
        def notice(attempt: int, delay: float) -> None:
            output.err().print(f"backend busy, retrying in {delay:.1f}s (#{attempt})…")

        cfg = self.cfg()
        retry = RetryPolicy(enabled=self.wait_s > 0, budget_s=self.wait_s, on_retry=notice)
        timeout = httpx.Timeout(cfg.timeout_s, connect=5.0, write=30.0, pool=5.0)
        return XllamaClient(
            cfg.base_url,
            retry=retry,
            api_key=cfg.api_key,
            timeout=timeout,
            # Only an xllama console's /health lists the sampling fields it takes.
            negotiate_sampling=cfg.backend in ("auto", "xllama"),
            server_info=self._health_body,
        )

    def model(self, explicit: str | None) -> str | None:
        return explicit or self.cfg().model

    def _health(self, client: XllamaClient) -> dict[str, Any]:
        # Best effort, like all metadata: {} falls back to the tables. Read
        # once per command; the clients made after it start with it.
        if self._health_body is None:
            self._health_body = client.server_info()
        return self._health_body

    def backend(self, client: XllamaClient) -> str:
        """``xllama`` or ``openai``; ``auto`` asks ``/health`` once."""
        if self._backend is None:
            configured = self.cfg().backend
            if configured != "auto":
                self._backend = configured
            else:
                service = self._health(client).get("service")
                self._backend = "xllama" if service == "xllama" else "openai"
        return self._backend

    def capabilities(self, client: XllamaClient) -> frozenset[str]:
        """What the server reports in /health, else the per-kind table (older servers)."""
        kind = self.backend(client)
        reported = backend_mod.from_health(self._health(client)) if kind == "xllama" else None
        if reported is not None:
            return reported
        return backend_mod.CAPABILITIES.get(kind, frozenset())

    def require(self, client: XllamaClient, capability: Capability, command: str) -> None:
        try:
            backend_mod.require_in(
                self.capabilities(client), self.backend(client), capability, command
            )
        except XlrError as exc:
            fail(exc)

    def models(self, client: XllamaClient, *, refresh: bool = False) -> list[ModelInfo]:
        """``/v1/models``, cached; ``refresh`` re-reads it (the active model changes)."""
        if self._models is None or refresh:
            self._models = client.list_models()
        return self._models

    def catalog_or_empty(self, client: XllamaClient) -> Downloadable:
        """What the console can download (``GET /api/catalog``), None when the
        console predates it; [] when it cannot be read now or the backend is
        not xllama (no suggestions, and no claim that the console is old)."""
        if self.backend(client) != "xllama":
            return []
        try:
            return client.catalog()
        except Exception:  # best effort, like _safe_models: a hint never fails a command
            return []

    def cached_model_ids(self) -> tuple[str, ...]:
        """Chat models for /model completion (embedding and image models left out)."""
        return tuple(m.id for m in self._models or () if catalog.is_chat(m.id, m.raw))

    def pick_model(
        self, client: XllamaClient, explicit: str | None, *, session_model: str | None = None
    ) -> str:
        """The model to start with (``harness/model_choice`` rules).

        ``-m``, then a resumed session's model, then ``XLR_MODEL`` or the
        saved default; else the active chat model, else the first one. A
        ``-m`` or ``XLR_MODEL`` id that ``validate`` refuses is an error with
        its hint; a refused session model or saved default (deleted, renamed)
        falls back to the backend's default with a note, so xlr still starts."""
        listed = self._safe_models(client)
        backend = self.backend(client)
        # XLR_MODEL is typed for this run, like -m; a saved default is not.
        configured = "env" if os.environ.get(cfgmod.ENV_MODEL) else "config"
        for candidate, source in (
            (explicit, "-m"),
            (session_model, "session"),
            (None if explicit else self.cfg().model, configured),
        ):
            if not candidate:
                continue
            verdict = model_choice.validate(
                candidate, listed, backend, lambda: self.catalog_or_empty(client)
            )
            if verdict.ok and verdict.model:
                if verdict.note:
                    output.err().print(f"[yellow]note:[/] {verdict.note}", highlight=False)
                return verdict.model
            if source in ("session", "config"):
                # A saved model can go away (deleted, renamed): start anyway.
                whose = "the session's model" if source == "session" else "the default model"
                output.err().print(
                    f"[yellow]note:[/] {whose}: {verdict.note}; using the backend's default.",
                    highlight=False,
                )
                continue
            raise ConfigError(f"{verdict.note}.")
        chosen = model_choice.default_model(listed)
        if chosen is None:
            raise ConfigError("No model to use: pass -m ID (see `xlr model ls`).")
        return chosen

    def saved_default_model(self) -> str | None:
        """The default written for this console (profile, else top level);
        None when the URL comes from ``--base-url`` or ``XLR_BASE_URL``."""
        cfg = self.cfg()
        if cfg.source in ("flag", "env"):
            return None
        try:
            return cfgmod.saved_default_model(cfg.profile, config_path=cfg.config_path)
        except XlrError:
            return None

    def remember_model(self, model: str) -> str | None:
        """/model: keep the choice as the default for the next start, when
        there is a table to keep it in and it changed. Returns a note."""
        cfg = self.cfg()
        if cfg.source in ("flag", "env"):
            return None  # nothing to save it in: this run only
        if cfgmod.saved_default_model(cfg.profile, config_path=cfg.config_path) == model:
            return None
        return self.save_default_model(model)

    def save_default_model(self, model: str | None) -> str:
        """Make ``model`` (None: none) the default for new sessions, where the
        resolved URL comes from: the profile, else the top-level table. A URL
        from ``--base-url`` or ``XLR_BASE_URL`` has no table to keep it in.
        Returns what to tell the user."""
        cfg = self.cfg()
        if cfg.source in ("flag", "env"):
            where = "--base-url" if cfg.source == "flag" else cfgmod.ENV_BASE_URL
            raise ConfigError(
                f"No default model to save: the URL comes from {where}. "
                "Save the console as a profile: xlr config profile add NAME URL."
            )
        cfgmod.save_default_model(model, profile=cfg.profile, config_path=cfg.config_path)
        where = f"profile {cfg.profile}" if cfg.profile else "the config file"
        said = f"default model for {where}: {model}" if model else f"no default model for {where}"
        overridden = os.environ.get(cfgmod.ENV_MODEL)
        if overridden and overridden != model:
            said += f" ({cfgmod.ENV_MODEL}={overridden} overrides it while set)"
        self._cfg = None  # read again: the next cfg() sees the new default
        return said

    def model_profile(self, client: XllamaClient, model_id: str | None) -> ModelProfile:
        if model_id not in self._profiles:
            entry = next((m.raw for m in self._safe_models(client) if m.id == model_id), None)
            self._profiles[model_id] = models_mod.resolve(
                model_id, backend=self.backend(client), client=client, entry=entry
            )
        return self._profiles[model_id]

    def models_or_empty(self, client: XllamaClient, *, refresh: bool = False) -> list[ModelInfo]:
        """Like ``models`` but never fails (an empty list: nothing to check against)."""
        try:
            return self.models(client, refresh=refresh)
        except XlrError:
            return []

    def _safe_models(self, client: XllamaClient) -> list[ModelInfo]:
        """Best effort: metadata must never make a command fail."""
        try:
            return self.models(client)
        except Exception:
            return []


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


def resume_session(store: SessionStore, *, cont: bool, cid: str | None) -> Session | None:
    """Resolve a continuation exactly once, before choosing the execution backend."""
    try:
        if cid is not None:
            return store.load(cid)
        if cont:
            latest = store.latest()
            if latest is None:
                fail(XlrError("No saved session to continue. Use --save to start one."))
            return latest
    except XlrError as exc:
        fail(exc)
    return None


ToolsOpt = Annotated[
    str | None,
    typer.Option(
        "--tools",
        "-t",
        help="Tool profile: none (plain chat), read, edit, shell, web, all (auto = all).",
    ),
]


CwdOpt = Annotated[Path, typer.Option("--cwd", help="Working directory the tools are confined to.")]


JsonOpt = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]

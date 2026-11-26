# SPDX-License-Identifier: MIT
"""Shared CLI state and helpers."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import indent
from typing import Annotated, Any, NoReturn

import httpx
import typer
from rich.markup import escape
from rich.text import Text

from xllama_remote.api import backend as backend_mod
from xllama_remote.api import catalog
from xllama_remote.api import config as cfgmod
from xllama_remote.api.backend import Capability
from xllama_remote.api.client import ModelInfo, RetryPolicy, XllamaClient
from xllama_remote.api.config import ResolvedConfig
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.harness import mcp as mcp_mod
from xllama_remote.harness import model_choice, sandbox
from xllama_remote.harness import models as models_mod
from xllama_remote.harness import trust as trust_mod
from xllama_remote.harness.agent import Agent, AgentEvent
from xllama_remote.harness.hooks import HookSpec
from xllama_remote.harness.language import NAMES
from xllama_remote.harness.models import ModelProfile
from xllama_remote.harness.permissions import NO_READ_NAMES, ApprovalRequest, Mode, Permissions
from xllama_remote.harness.sandbox import SandboxMode
from xllama_remote.harness.sessions import Session, SessionStore
from xllama_remote.harness.tools import Tool, get_tools
from xllama_remote.harness.tools.registry import WEB_TOOLS
from xllama_remote.harness.web import Web
from xllama_remote.harness.web import extract as web_extract
from xllama_remote.harness.web import settings as web_settings_mod
from xllama_remote.harness.web.fetch import Fetcher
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
        return XllamaClient(cfg.base_url, retry=retry, api_key=cfg.api_key, timeout=timeout)

    def model(self, explicit: str | None) -> str | None:
        return explicit or self.cfg().model

    def _health(self, client: XllamaClient) -> dict[str, Any]:
        if self._health_body is None:
            try:
                self._health_body = client.health()
            except Exception:  # best effort, like all metadata: fall back to the table
                self._health_body = {}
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

    def cached_model_ids(self) -> tuple[str, ...]:
        """Chat models for /model completion (embedding and image models left out)."""
        return tuple(m.id for m in self._models or () if catalog.is_chat(m.id, m.raw))

    def pick_model(
        self, client: XllamaClient, explicit: str | None, *, session_model: str | None = None
    ) -> str:
        """The model to start with (``harness/model_choice`` rules).

        ``-m``, then a resumed session's model, then the config's; else the
        active chat model, else the first one. An explicit or configured id that
        ``validate`` refuses is an error with its hint; a session's refused
        model (deleted, renamed) falls back to the default with a note, so the
        conversation can still be resumed."""
        listed = self._safe_models(client)
        backend = self.backend(client)
        for candidate, source in (
            (explicit, "-m"),
            (session_model, "session"),
            (None if explicit else self.cfg().model, "config"),
        ):
            if not candidate:
                continue
            verdict = model_choice.validate(candidate, listed, backend)
            if verdict.ok and verdict.model:
                if verdict.note:
                    output.err().print(f"[yellow]note:[/] {verdict.note}", highlight=False)
                return verdict.model
            if source == "session":
                output.err().print(
                    f"[yellow]note:[/] the session's model: {verdict.note}; using the default.",
                    highlight=False,
                )
                continue
            raise ConfigError(f"{verdict.note}.")
        chosen = model_choice.default_model(listed)
        if chosen is None:
            raise ConfigError("No model to use: pass -m ID (see `xlr model ls`).")
        return chosen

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


def tty_approver() -> Any:
    """An approval callback on an interactive terminal, else None (deny)."""
    if not output.can_ask():
        return None

    def ask(summary: str) -> bool:
        output.err().print(Text.assemble(("\nAllow? ", "bold yellow"), output.literal(summary)))
        return typer.confirm("Run it", default=False, err=True)

    return ask


def repl_approver(cwd: Path | None = None) -> Callable[[ApprovalRequest], bool] | None:
    if not output.can_ask():
        return None

    def ask(request: ApprovalRequest) -> bool:
        # One question line, then what would run, indented and dim. Only the
        # target is shortened: the summary is shown exactly as it would run
        # (shortening paths inside a shell command can change its meaning).
        from xllama_remote.ui.render import short_paths

        raw_target = str(request.target)
        same_as_cwd = cwd is not None and Path(raw_target).resolve() == Path(cwd).resolve()
        target = "" if same_as_cwd else short_paths(raw_target, cwd)
        details = indent(output.literal(request.summary), "    ")
        output.err().print(
            Text.assemble(
                ("? ", "bold yellow"),
                ("Allow ", "bold"),
                (output.literal(str(request.tool)), "bold cyan"),
                (f" on {output.literal(target)}" if target else "", "bold"),
                "\n",
                (details, "dim"),
            ),
            soft_wrap=True,
        )
        try:
            return typer.confirm("  Run it", default=False, err=True)
        except typer.Abort as exc:
            # Typer normalizes both Ctrl+C and EOF to Abort. The REPL owns the turn.
            raise KeyboardInterrupt from exc

    return ask


# The config readers below raise ConfigError/XlrError instead of exiting, so
# the REPL and the daemon can report a bad table and carry on; the commands
# that call them turn the error into ``fail``.


def sandbox_mode() -> SandboxMode:
    """``[agent] sandbox`` from the config file (default ``auto``)."""
    raw = cfgmod.section("agent").get("sandbox", "auto")
    if raw not in sandbox.MODES:
        raise ConfigError(
            f"[agent] sandbox must be one of {', '.join(sandbox.MODES)}, not {raw!r}."
        )
    return raw  # type: ignore[no-any-return]


def mcp_servers() -> list[mcp_mod.ServerSpec]:
    """``[mcp.servers.*]`` from the config file, validated."""
    return mcp_mod.parse_servers(cfgmod.section("mcp"))


def new_mcp_hub(tools: str, cwd: Path) -> mcp_mod.McpHub:
    """The (not yet started) hub for the enabled MCP servers; raises XlrError
    on a bad ``[mcp]`` table. Nothing starts with ``-t none`` or no server."""
    specs = mcp_mod.parse_servers(cfgmod.section("mcp")) if tools != "none" else []
    return mcp_mod.McpHub(
        specs,
        cwd=cwd.resolve(),
        reserved={t.name for t in get_tools("all")},
        on_warning=lambda m: output.err().print(
            Text.assemble(("warning: ", "yellow"), output.literal(m))
        ),
    )


@contextmanager
def mcp_hub(tools: str, cwd: Path) -> Iterator[mcp_mod.McpHub]:
    """Connections to the enabled MCP servers, for one run or REPL session."""
    try:
        hub = new_mcp_hub(tools, cwd)
    except XlrError as exc:
        fail(exc)
    try:
        with hub:
            yield hub
    except XlrError as exc:
        fail(exc)


def web_settings() -> web_settings_mod.WebSettings:
    """``[web]`` from the config file, validated."""
    return web_settings_mod.parse(cfgmod.table("web"))


def permissions(cwd: Path, mode: Mode) -> Permissions:
    agent_cfg = cfgmod.section("agent")
    web = web_settings()
    allow = [s for s in agent_cfg.get("allow_shell", []) if isinstance(s, str)]
    deny = [s for s in agent_cfg.get("deny", []) if isinstance(s, str)]
    return Permissions(
        cwd=cwd,
        mode=mode,
        allow_shell=allow,
        allow_mcp=mcp_mod.allowed(mcp_servers()),
        deny=deny,
        ask=tty_approver(),
        sandbox=sandbox_mode(),
        sandbox_read=sandbox_read(agent_cfg.get("sandbox_read", [])),
        allow_web=web.allow_domains,
        allow_search=web.allow_search,
    )


def sandbox_read(raw: object) -> list[Path]:
    """``[agent] sandbox_read``, checked now so a bad path fails before any command."""
    if not isinstance(raw, list) or not all(isinstance(p, str) for p in raw):
        raise ConfigError("[agent] sandbox_read must be a list of paths (strings).")
    try:
        return sandbox.check_read_paths([Path(p) for p in raw], no_read=NO_READ_NAMES)
    except sandbox.SandboxRefused as exc:
        raise ConfigError(f"[agent] {exc}") from exc


def note_sandbox(perms: Permissions, tool_list: list[Tool]) -> None:
    """Say once when shell commands will run unconfined under ``sandbox = "auto"``."""
    global _SANDBOX_NOTED
    if perms.sandbox != "auto" or _SANDBOX_NOTED:
        return
    if not any(t.name == "run_shell" for t in tool_list):
        return
    status = sandbox.probe()
    if not status.available:
        _SANDBOX_NOTED = True
        output.err().print(
            f"[yellow]note:[/] shell commands run without an OS sandbox ({status.reason}); "
            'set [agent] sandbox = "off" to silence this or "bwrap" to require it.',
            highlight=False,
        )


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


ToolsOpt = Annotated[
    str,
    typer.Option(
        "--tools",
        "-t",
        help="Tool profile: none (plain chat), read, edit, shell, web, all (auto = all).",
    ),
]
CwdOpt = Annotated[Path, typer.Option("--cwd", help="Working directory the tools are confined to.")]
JsonOpt = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]


_WARNED: set[str] = set()
_SANDBOX_NOTED = False


def language_note(model: str | None, profile: ModelProfile, language: str | None) -> str | None:
    """Once per model+language: the model card does not list this language."""
    key = f"lang:{model}:{language}"
    if profile.covers(language) is not False or key in _WARNED:
        return None
    _WARNED.add(key)
    name = NAMES.get(language or "", language)
    langs = ", ".join(profile.languages or ())
    return f"{model}'s model card doesn't list {name} ({langs}); replies may drift"


def warn_language(model: str | None, profile: ModelProfile, language: str | None) -> None:
    note = language_note(model, profile, language)
    if note:
        output.err().print(f"[yellow]note:[/] {escape(output.literal(note))}", highlight=False)


def mode_for(accept_edits: bool, yolo: bool) -> Mode:
    return "yolo" if yolo else "accept-edits" if accept_edits else "default"


def make_agent(
    client: XllamaClient,
    *,
    model: str | None,
    tools: str,
    cwd: Path,
    mode: Mode,
    profile: ModelProfile | None = None,
    max_steps: int = 8,
    max_tokens: int = 512,
    on_event: Callable[[AgentEvent], None] | None = None,
    extra_tools: list[Tool] | None = None,
) -> Agent:
    """An agent with the ``tools`` profile plus ``extra_tools`` (MCP), if any."""
    web = web_settings()
    try:
        tool_list = get_tools(tools, web=web.in_profiles)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if web.provider is None:  # never offer a tool that cannot work
        tool_list = [t for t in tool_list if t.name != "web_search"]
    if tools != "none":
        tool_list += extra_tools or []
    if profile and tool_list and not profile.tools and model not in _WARNED:
        _WARNED.add(model or "")
        source = profile.sources.get("tools", "default")
        output.err().print(
            f"[yellow]note:[/] {model} is not known to support tool calls (source: {source}); "
            f'set [models."{model}"] tools = true if it does.'
        )
    perms = permissions(cwd, mode)
    note_sandbox(perms, tool_list)
    has_web = any(t.name in WEB_TOOLS for t in tool_list)
    if has_web and not web_extract.available() and "web-extract" not in _WARNED:
        _WARNED.add("web-extract")
        output.err().print(f"[yellow]note:[/] {web_extract.INSTALL_HINT}", highlight=False)
    return Agent(
        client,
        tools=tool_list,
        permissions=perms,
        model=model,
        hooks=hook_specs(),
        max_steps=max_steps,
        max_tokens=max_tokens,
        on_event=on_event,
        profile=profile,
        web=Web(Fetcher(max_bytes=web.max_bytes), web.provider) if has_web else None,
    )


def ensure_trust(
    cwd: Path, tools: str, *, assume: bool = False, allow_chat_fallback: bool = False
) -> str:
    """The tool profile to use in ``cwd``: unchanged if trusted, else ask or refuse."""
    import os

    if tools == "none" or assume or os.environ.get("XLR_TRUST") == "1":
        return tools
    here = cwd.resolve()
    if trust_mod.is_trusted(here, cfgmod.trusted_dirs()):
        return tools
    home = trust_mod.is_home(here)
    if not output.can_ask():
        hint = "pass --trust, or run `xlr trust` in that folder once"
        error = ConfigError(f"{here} is not a trusted folder for tools; {hint} (or use -t none).")
        if allow_chat_fallback:
            output.err().print(str(error), markup=False)
            return "none"
        fail(error)
    con = output.err()
    from xllama_remote.ui.render import short_paths

    shown = escape(output.literal(short_paths(str(here), None) if not home else "~"))
    con.print(
        f"[bold yellow]?[/] [bold]Use tools ({escape(tools)}) in {shown}"
        + (" for this session?[/] [dim](home is never trusted for good)[/]" if home else "?[/]"),
        highlight=False,
        soft_wrap=True,
    )
    choices = {"o": "once", "n": "no"} if home else {"a": "always", "o": "once", "n": "no"}
    label = " / ".join(f"[{k}]{v[1:]}" if k != "n" else "[N]o" for k, v in choices.items())
    words = {word: key for key, word in choices.items()}
    while True:
        # The label marks the default ([N]o), so typer's "[n]" is not repeated.
        typed = typer.prompt(label, default="n", show_default=False, err=True).strip().lower()
        answer = typed if typed in choices else words.get(typed, "")
        if answer:
            break
        con.print(f"please answer {', '.join(choices)} (or {', '.join(words)})")
    if answer == "a":
        cfgmod.trust_dir(here)
        con.print(f"[dim]  trusted from now on: {shown}[/]", highlight=False)
        return tools
    if answer == "o":
        return tools  # the status bar shows the tools
    con.print("[dim]  plain chat this session (xlr trust to allow tools here)[/]")
    return "none"

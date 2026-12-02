# SPDX-License-Identifier: MIT
"""The agent a command runs: approvals, sandbox, permissions, hooks, MCP, the
web tools and the notes printed about them."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from textwrap import indent
from typing import Any

import typer
from rich.markup import escape
from rich.text import Text

from xllama_remote.api import config as cfgmod
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.cli.state import fail
from xllama_remote.harness import mcp as mcp_mod
from xllama_remote.harness import sandbox
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.agent_types import DEFAULT_MAX_STEPS, AgentEvent
from xllama_remote.harness.hooks import HookSpec
from xllama_remote.harness.language import NAMES
from xllama_remote.harness.models import ModelProfile, backend_refuses_tools
from xllama_remote.harness.permissions import NO_READ_NAMES, ApprovalRequest, Mode, Permissions
from xllama_remote.harness.sandbox import SandboxMode
from xllama_remote.harness.tools import Tool, control, get_tools
from xllama_remote.harness.tools.registry import WEB_TOOLS
from xllama_remote.harness.web import Web
from xllama_remote.harness.web import extract as web_extract
from xllama_remote.harness.web import settings as web_settings_mod
from xllama_remote.harness.web.fetch import Fetcher
from xllama_remote.ui import output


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


def sandbox_mode() -> SandboxMode:
    """``[agent] sandbox`` from the config file (default ``auto``)."""
    raw = cfgmod.section("agent").get("sandbox", "auto")
    for mode in sandbox.MODES:
        if raw == mode:
            return mode
    raise ConfigError(f"[agent] sandbox must be one of {', '.join(sandbox.MODES)}, not {raw!r}.")


def mcp_servers() -> list[mcp_mod.ServerSpec]:
    """``[mcp.servers.*]`` from the config file, validated."""
    return mcp_mod.parse_servers(cfgmod.section("mcp"))


def interactive_tools() -> str:
    from xllama_remote.harness.tools.registry import known_profile

    configured = cfgmod.section("agent").get("interactive_tools", "read")
    if not isinstance(configured, str) or not known_profile(configured):
        raise ConfigError("[agent] interactive_tools must be a tool profile (see xlr --help).")
    return configured


def new_mcp_hub(tools: str, cwd: Path) -> mcp_mod.McpHub:
    """The (not yet started) hub for the enabled MCP servers; raises XlrError
    on a bad ``[mcp]`` table. Nothing starts with ``-t none`` or no server."""
    specs = mcp_mod.parse_servers(cfgmod.section("mcp")) if tools != "none" else []
    return mcp_mod.McpHub(
        specs,
        cwd=cwd.resolve(),
        # The control tools too: an MCP "finish" is exposed as <server>_finish.
        reserved={t.name for t in get_tools("all")} | control.NAMES,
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


def allow_shell() -> list[str]:
    """``[agent] allow_shell`` patterns from the config file."""
    return [s for s in cfgmod.section("agent").get("allow_shell", []) if isinstance(s, str)]


def permissions(cwd: Path, mode: Mode) -> Permissions:
    agent_cfg = cfgmod.section("agent")
    web = web_settings()
    allow = allow_shell()
    deny = [s for s in agent_cfg.get("deny", []) if isinstance(s, str)]
    confine = sandbox_mode()
    # Refused at load, before any command: unattended and unconfined together.
    if refusal := sandbox.allow_shell_refusal(confine, allow):
        raise ConfigError(f"[agent] {refusal}")
    return Permissions(
        cwd=cwd,
        mode=mode,
        allow_shell=allow,
        allow_mcp=mcp_mod.allowed(mcp_servers()),
        deny=deny,
        ask=tty_approver(),
        sandbox=confine,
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
    """Say once on this process's stderr when shell commands will run unconfined.

    The same wording is a turn ``warning`` from the agent, which attached
    clients see. ``make_agent`` calls this only when it has no ``on_event``,
    so a direct session is not told twice; the daemon still prints here.
    """
    global _SANDBOX_NOTED
    if _SANDBOX_NOTED or not any(t.name == "run_shell" for t in tool_list):
        return
    notice = sandbox.unconfined_notice(perms.sandbox)
    if notice is None:
        return
    _SANDBOX_NOTED = True
    output.err().print(f"[yellow]note:[/] {notice}", highlight=False)


def hook_specs() -> list[HookSpec]:
    return [h for h in (HookSpec.parse(raw) for raw in cfgmod.hooks()) if h is not None]


_WARNED: set[str] = set()


_SANDBOX_NOTED = False


def language_note(model: str | None, profile: ModelProfile, language: str | None) -> str | None:
    """Once per model+language: the model card does not list this language."""
    key = f"lang:{model}:{language}"
    if profile.covers(language) is not False or key in _WARNED:
        return None
    _WARNED.add(key)
    name = NAMES.get(language or "", language)
    return f"{model}'s model card doesn't list {name}. Replies may switch languages."


def warn_language(model: str | None, profile: ModelProfile, language: str | None) -> None:
    note = language_note(model, profile, language)
    if note:
        output.err().print(f"[yellow]note:[/] {escape(output.literal(note))}", highlight=False)


def no_tools_note(model: str | None) -> str:
    """What a run says when the backend reports that its model cannot call tools."""
    return (
        f"the backend reports that {model} cannot call tools: replies come without tools; "
        "/model to switch to a model that can"
    )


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
    max_steps: int = DEFAULT_MAX_STEPS,
    max_tokens: int = 512,
    on_event: Callable[[AgentEvent], None] | None = None,
    extra_tools: list[Tool] | None = None,
) -> Agent:
    """An agent with the ``tools`` profile plus ``extra_tools`` (MCP), if any."""
    web = web_settings()
    try:
        tool_list = get_tools(tools, web=web.in_profiles, search=web.provider is not None)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if tools != "none":
        tool_list += extra_tools or []
    if profile and tool_list and not profile.tools:
        source = profile.sources.get("tools", "default")
        if backend_refuses_tools(profile):
            tool_list = []
            if model not in _WARNED:
                _WARNED.add(model or "")
                output.err().print(f"[yellow]note:[/] {no_tools_note(model)}", highlight=False)
        elif model not in _WARNED:
            _WARNED.add(model or "")
            output.err().print(
                f"[yellow]note:[/] {model} is not known to support tool calls (source: {source}); "
                f'set [models."{model}"] tools = true if it does.'
            )
    perms = permissions(cwd, mode)
    if on_event is None:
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
        environment=profile.environment if profile else None,
        profile=profile,
        web=Web(Fetcher(max_bytes=web.max_bytes), web.provider) if has_web else None,
    )

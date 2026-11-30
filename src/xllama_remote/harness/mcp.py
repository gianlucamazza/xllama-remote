# SPDX-License-Identifier: MIT
"""MCP client: tools from Model Context Protocol servers, in the same registry.

Off by default. Each server is a ``[mcp.servers.<name>]`` table and runs
only with ``enabled = true``::

    [mcp.servers.time]
    command = ["uvx", "mcp-server-time"]     # stdio: started by xlr, stopped on exit
    enabled = true
    allow = ["get_current_time"]             # these tools run without asking

    [mcp.servers.github]
    url = "https://api.githubcopilot.com/mcp/"   # Streamable HTTP
    bearer_token_env = "GITHUB_TOKEN"            # the token itself never goes in the file
    enabled = true
    tools = ["search_issues", "create_issue"]    # register only these

Only variables named in ``env = ["NAME", ...]`` reach a stdio server, on top
of the SDK's safe default environment (``PATH``, ``HOME``…). Server stderr
goes to ``<cache>/xlr/mcp/<name>.log``.

The official SDK (``pip install 'xllama-remote[mcp]'``) is async; one event
loop on a background thread owns every connection, and the sync agent loop
calls into it. MCP tools carry risk ``mcp``: the permission engine asks for
each call unless the tool is in ``allow`` (rules name them ``server.tool``),
and tool retrieval trims them per turn to the model's ``max_tools``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import ipaddress
import json
import os
import re
import threading
from collections.abc import Callable, Coroutine, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO, TypeVar
from urllib.parse import urlsplit

from xllama_remote.api.errors import ConfigError
from xllama_remote.harness.tools import Tool, ToolContext, ToolError

T = TypeVar("T")
NAME_OK = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # what OpenAI-style APIs accept
DESCRIPTION_CHARS = 300
CONNECT_TIMEOUT_S = 30.0
CALL_TIMEOUT_S = 60.0
HTTP_TIMEOUT_S = 30.0  # connect/write/pool, as in the SDK's default HTTP client
HTTP_READ_TIMEOUT_S = 300.0
INSTALL_HINT = "MCP needs the optional SDK: uv tool install 'xllama-remote[mcp]'"
SCHEMA_NOISE = ("$schema", "title")


@dataclass(frozen=True)
class ServerSpec:
    name: str
    command: tuple[str, ...] = ()
    url: str | None = None
    env: tuple[str, ...] = ()
    bearer_token_env: str | None = None
    allow: tuple[str, ...] = ()
    tools: tuple[str, ...] | None = None  # None = every tool the server lists
    enabled: bool = False
    timeout_s: float = CALL_TIMEOUT_S


def _loopback(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _strings(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{where} must be a list of strings.")
    return tuple(value)


def parse_servers(section: dict[str, Any]) -> list[ServerSpec]:
    """Every ``[mcp.servers.*]`` table, validated (enabled or not)."""
    raw = section.get("servers", {})
    if not isinstance(raw, dict):
        raise ConfigError("[mcp.servers] must be a table of servers.")
    specs = []
    for name, table in raw.items():
        where = f"[mcp.servers.{name}]"
        if not isinstance(table, dict):
            raise ConfigError(f"{where} must be a table.")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ConfigError(f"{where}: server names use letters, digits, - and _.")
        command = _strings(table["command"], f"{where} command") if "command" in table else ()
        url = table.get("url")
        if bool(command) == bool(url):
            raise ConfigError(f'{where} needs exactly one of command = [...] or url = "...".')
        if url is not None and (
            not isinstance(url, str) or not url.startswith(("http://", "https://"))
        ):
            raise ConfigError(f"{where} url must be an http(s) URL.")
        bearer = table.get("bearer_token_env")
        if bearer is not None and (not isinstance(bearer, str) or not url):
            raise ConfigError(
                f"{where} bearer_token_env is an environment variable name, for url servers."
            )
        if (
            bearer is not None
            and isinstance(url, str)
            and url.startswith("http://")
            and not _loopback(url)
        ):
            raise ConfigError(
                f"{where} bearer_token_env needs an https:// url (plain http only on localhost):"
                " the token would cross the network unencrypted."
            )
        timeout = table.get("timeout_s", CALL_TIMEOUT_S)
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ConfigError(f"{where} timeout_s must be a positive number.")
        specs.append(
            ServerSpec(
                name=name,
                command=command,
                url=url,
                env=_strings(table.get("env", []), f"{where} env"),
                bearer_token_env=bearer,
                allow=_strings(table.get("allow", []), f"{where} allow"),
                tools=_strings(table["tools"], f"{where} tools") if "tools" in table else None,
                enabled=table.get("enabled") is True,
                timeout_s=float(timeout),
            )
        )
    return specs


def allowed(specs: Iterable[ServerSpec]) -> set[str]:
    """``server.tool`` names that run without asking."""
    return {f"{s.name}.{tool}" for s in specs if s.enabled for tool in s.allow}


def clean_schema(schema: object) -> dict[str, Any]:
    """The input schema without keys that cost tokens and tell the model nothing."""

    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k not in SCHEMA_NOISE}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    cleaned = strip(schema) if isinstance(schema, dict) else {}
    cleaned.setdefault("type", "object")
    cleaned.setdefault("properties", {})
    return cleaned


def short_description(text: str | None, fallback: str) -> str:
    """The description on one line, at most :data:`DESCRIPTION_CHARS`: small context windows.

    Every paragraph counts (a second one often holds the rules for the
    arguments); what does not fit is still indexed for retrieval (``Tool.doc``)."""
    flat = " ".join((text or "").split()) or fallback
    if len(flat) <= DESCRIPTION_CHARS:
        return flat
    cut = flat[:DESCRIPTION_CHARS].rsplit(" ", 1)[0]
    return cut + "…"


def exposed_name(server: str, tool: str, taken: set[str]) -> str:
    """The tool's own name when valid and free, else ``server_tool``."""
    if NAME_OK.match(tool) and tool not in taken:
        return tool
    base = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}_{tool}")[:64]
    name, n = base, 2
    while name in taken:
        suffix = f"_{n}"
        name, n = base[: 64 - len(suffix)] + suffix, n + 1
    return name


def result_text(result: Any) -> str:
    """Text of a ``CallToolResult``; an error result raises :class:`ToolError`."""
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        kind = getattr(item, "type", "")
        if kind == "text":
            parts.append(item.text)
        elif kind == "resource" and isinstance(getattr(item.resource, "text", None), str):
            parts.append(item.resource.text)
        elif kind == "resource_link":
            parts.append(f"[resource: {getattr(item, 'uri', '')}]")
        else:
            parts.append(f"[{kind or 'non-text'} content omitted]")
    structured = getattr(result, "structured_content", None)
    if not parts and structured is not None:
        parts.append(json.dumps(structured, ensure_ascii=False))
    text = "\n".join(parts).strip() or "(no output)"
    if getattr(result, "is_error", False):
        raise ToolError(text)
    return text


@dataclass
class _Server:
    spec: ServerSpec
    client: Any = None
    task: asyncio.Task[None] | None = None
    tools: list[Any] = field(default_factory=list)
    error: str | None = None
    missing: list[str] = field(default_factory=list)  # names in tools/allow it doesn't have


def _log_dir() -> Path:
    from platformdirs import user_cache_dir

    return Path(user_cache_dir("xlr", "gianlucamazza")) / "mcp"


class McpHub:
    """Connections to the enabled servers for one xlr process (context manager)."""

    def __init__(
        self,
        specs: Iterable[ServerSpec],
        *,
        cwd: Path,
        reserved: Iterable[str] = (),
        on_warning: Callable[[str], None] = lambda _m: None,
        target: Callable[[ServerSpec], Any] | None = None,
        connect_timeout_s: float = CONNECT_TIMEOUT_S,
    ) -> None:
        self.servers = [_Server(s) for s in specs if s.enabled]
        self.cwd = cwd
        self.reserved = set(reserved)
        self.warn = on_warning
        self._target = target or self._default_target
        self.connect_timeout_s = connect_timeout_s
        self.tools: list[Tool] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop: asyncio.Event | None = None
        self._logs: list[TextIO] = []
        self._http: list[Any] = []  # HTTP clients we created; the SDK closes only its own

    # -- lifecycle -------------------------------------------------------------

    def _open_log(self, path: Path) -> TextIO:
        """A server's stderr log, appended to; closed when the hub exits."""
        log = path.open("a", encoding="utf-8")
        self._logs.append(log)
        return log

    def __enter__(self) -> McpHub:
        if not self.servers:
            return self
        if importlib.util.find_spec("mcp") is None:
            raise ConfigError(INSTALL_HINT)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="xlr-mcp", daemon=True)
        self._thread.start()
        try:
            self._run(self._start_all(), timeout=self.connect_timeout_s + 10)
        except BaseException:
            self.close()  # never leave the loop thread or started servers behind
            raise
        self._register()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        try:
            self._run(self._stop_all(), timeout=10)
        except Exception as exc:  # shutdown is best effort; never mask the real error
            self.warn(f"MCP shutdown: {exc}")
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        if thread.is_alive():  # a server ignored cancellation; the daemon thread dies with us
            self.warn("MCP: event loop did not stop within 5 s")
        else:
            loop.close()
        self._loop = self._thread = None
        for log in self._logs:
            log.close()

    def _run(self, coro: Coroutine[Any, Any, T], *, timeout: float) -> T:
        assert self._loop is not None
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout)
        except BaseException:
            future.cancel()
            raise

    # -- async side ------------------------------------------------------------

    def _default_target(self, spec: ServerSpec) -> Any:
        if spec.url:
            from mcp.client.streamable_http import streamable_http_client

            token = os.environ.get(spec.bearer_token_env) if spec.bearer_token_env else None
            if spec.bearer_token_env and not token:
                raise ConfigError(
                    f"{spec.bearer_token_env} is not set (bearer token for {spec.name})."
                )
            if token is None:
                return spec.url
            import httpx2

            # Same timeouts as the SDK's own client: a response stream may stay open.
            http = httpx2.AsyncClient(
                headers={"Authorization": f"Bearer {token}"},
                timeout=httpx2.Timeout(HTTP_TIMEOUT_S, read=HTTP_READ_TIMEOUT_S),
            )
            self._http.append(http)
            return streamable_http_client(spec.url, http_client=http)
        from mcp.client.stdio import StdioServerParameters

        env = {name: os.environ[name] for name in spec.env if name in os.environ}
        return StdioServerParameters(
            command=spec.command[0], args=list(spec.command[1:]), env=env, cwd=self.cwd
        )

    async def _serve(self, server: _Server, ready: asyncio.Future[None]) -> None:
        from mcp import Client
        from mcp.client.stdio import StdioServerParameters, stdio_client

        assert self._stop is not None
        spec = server.spec
        try:
            target = self._target(spec)
            if isinstance(target, StdioServerParameters):
                log_dir = _log_dir()
                log_dir.mkdir(parents=True, exist_ok=True)
                # Kept open while the server runs; closed with the hub (self._logs).
                log = await asyncio.to_thread(self._open_log, log_dir / f"{spec.name}.log")
                target = stdio_client(target, errlog=log)
            async with Client(target, read_timeout_seconds=spec.timeout_s) as client:
                server.client = client
                server.tools = await self._list_tools(client)
                ready.set_result(None)
                await self._stop.wait()
        except Exception as exc:
            server.error = f"{exc.__class__.__name__}: {exc}"
            if not ready.done():
                ready.set_exception(exc)
            else:
                self.warn(f"MCP server {spec.name} stopped: {server.error}")
        finally:
            server.client = None

    @staticmethod
    async def _list_tools(client: Any) -> list[Any]:
        tools: list[Any] = []
        cursor = None
        while True:
            page = await client.list_tools(cursor=cursor)
            tools.extend(page.tools)
            cursor = page.next_cursor
            if not cursor:
                return tools

    async def _start_all(self) -> None:
        """Start every server; one that fails or is slow is reported and skipped."""
        self._stop = asyncio.Event()
        readies: list[asyncio.Future[None]] = []
        for server in self.servers:
            ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            server.task = asyncio.create_task(self._serve(server, ready))
            readies.append(ready)
        await asyncio.wait(readies, timeout=self.connect_timeout_s)
        for server, ready in zip(self.servers, readies, strict=True):
            if not ready.done():
                server.error = f"did not start within {self.connect_timeout_s:g} s"
                if server.task is not None:
                    server.task.cancel()
            elif ready.exception() is None:
                continue
            self.warn(f"MCP server {server.spec.name} not available: {server.error}")

    async def _stop_all(self) -> None:
        if self._stop is not None:
            self._stop.set()
        tasks = [s.task for s in self.servers if s.task is not None]
        await asyncio.gather(*tasks, return_exceptions=True)
        for http in self._http:
            await http.aclose()
        self._http.clear()

    async def _call(self, server: _Server, name: str, args: dict[str, Any]) -> Any:
        if server.client is None:
            raise ToolError(f"MCP server {server.spec.name} is not connected")
        return await server.client.call_tool(name, args, read_timeout_seconds=server.spec.timeout_s)

    # -- sync side -------------------------------------------------------------

    def call(self, server: _Server, name: str, args: dict[str, Any]) -> str:
        try:
            result = self._run(self._call(server, name, args), timeout=server.spec.timeout_s + 5)
        except ToolError:
            raise
        except TimeoutError as exc:
            raise ToolError(f"{server.spec.name}.{name} timed out") from exc
        except Exception as exc:
            raise ToolError(f"{server.spec.name}.{name} failed: {exc}") from exc
        return result_text(result)

    def _register(self) -> None:
        taken = set(self.reserved)
        for server in self.servers:
            listed = {remote.name for remote in server.tools}
            if server.client is not None:  # a server that failed has its own warning
                named = [*(server.spec.tools or ()), *server.spec.allow]
                server.missing = sorted({n for n in named if n not in listed})
                for n in server.missing:
                    self.warn(f"MCP server {server.spec.name} has no tool {n!r} (in tools/allow)")
            wanted = server.spec.tools
            for remote in server.tools:
                if wanted is not None and remote.name not in wanted:
                    continue
                name = exposed_name(server.spec.name, remote.name, taken)
                taken.add(name)
                self.tools.append(self._tool(server, remote, name))

    def _tool(self, server: _Server, remote: Any, name: str) -> Tool:
        spec = server.spec

        def run(args: dict[str, Any], _ctx: ToolContext) -> str:
            return self.call(server, remote.name, args)

        def summarize(args: dict[str, Any]) -> str:
            shown = json.dumps(args, ensure_ascii=False)
            shown = shown if len(shown) <= 400 else shown[:400] + "…"
            return f"MCP {spec.name}.{remote.name} {shown}"

        full = (remote.description or "").strip()
        short = short_description(full, remote.title or remote.name)
        return Tool(
            name,
            short,
            clean_schema(remote.input_schema),
            "mcp",
            run,
            summarize,
            server=spec.name,
            remote_name=remote.name if name != remote.name else None,
            doc=full if short.endswith("…") else "",  # the part the model doesn't see
        )

    def status(self) -> list[dict[str, Any]]:
        """Per-server state for ``xlr mcp ls``."""
        rows = []
        for s in self.servers:
            mine = [t for t in self.tools if t.server == s.spec.name]
            rows.append(
                {
                    "name": s.spec.name,
                    "connected": s.client is not None,
                    "error": s.error,
                    "tools": [t.name for t in mine],
                    "allowed": [t.name for t in mine if (t.remote_name or t.name) in s.spec.allow],
                    "missing": s.missing,
                }
            )
        return rows

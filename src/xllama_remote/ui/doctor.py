# SPDX-License-Identifier: MIT
"""``xlr doctor``: walk from configuration to a one-token chat, stopping at the
first broken layer with a hint for it."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

from xllama_remote.api import catalog
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.config import ResolvedConfig
from xllama_remote.api.errors import ApiBusyError, EndpointNotFoundError, XlrError
from xllama_remote.harness import sandbox
from xllama_remote.harness.sandbox import SandboxMode
from xllama_remote.harness.tools import ToolError
from xllama_remote.harness.web import extract
from xllama_remote.harness.web.search import Brave, Searxng
from xllama_remote.harness.web.settings import WebSettings


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    hint: str = ""

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _tcp(host: str, port: int, timeout: float) -> Check:
    start = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
    except OSError as exc:
        return Check(
            "tcp",
            False,
            f"{host}:{port}: {exc}",
            "Is xllama in the foreground with Settings → LAN API on? Same network? "
            "Port must be 1025–49151 (not 11443).",
        )
    return Check("tcp", True, f"{host}:{port} open in {(time.monotonic() - start) * 1000:.0f} ms")


def sandbox_check(
    mode: SandboxMode, status: sandbox.Status | None = None, *, allow_shell: Sequence[str] = ()
) -> Check:
    """How ``run_shell`` will be confined (local; no console needed)."""
    if mode == "off":
        return Check("sandbox", True, "off: shell commands run unconfined")
    status = status or sandbox.probe()
    if status.available:
        return Check("sandbox", True, f"bubblewrap ({status.reason}): no network, cwd only")
    hint = "Install bubblewrap, or allow unprivileged user namespaces."
    if refusal := sandbox.allow_shell_refusal(mode, allow_shell, status):
        return Check("sandbox", False, refusal, hint + " Tool runs refuse this config until then.")
    if mode == "bwrap":
        return Check("sandbox", False, status.reason, hint + " run_shell refuses to run.")
    return Check("sandbox", True, f"unavailable, commands run unconfined: {status.reason}", hint)


def web_check(settings: WebSettings, *, extractor: bool | None = None) -> Check:
    """Whether web_fetch can read pages and web_search has a working provider.

    SearXNG gets one real query (it is yours); Brave is only checked for its
    key, so doctor never spends API quota."""
    readable = extract.available() if extractor is None else extractor
    fetch = "web_fetch ready" if readable else "web_fetch needs the [web] extra"
    if settings.in_profiles:
        fetch += " (default profiles)"
    hint = "" if readable else extract.INSTALL_HINT
    provider = settings.provider
    if provider is None:
        # Web tools are optional: not set up is not a failure.
        return Check("web", True, f"{fetch}; no search provider ([web] search)", hint)
    if isinstance(provider, Brave):
        import os

        if not os.environ.get(provider.api_key_env):
            return Check("web", False, f"{fetch}; {provider.api_key_env} is not set", hint)
        return Check("web", readable, f"{fetch}; Brave Search key in {provider.api_key_env}", hint)
    try:
        found = provider.search("xllama", 1)
    except ToolError as exc:
        where = provider.url if isinstance(provider, Searxng) else provider.name
        return Check("web", False, f"{fetch}; {where}: {exc}", hint)
    return Check("web", readable, f"{fetch}; {provider.name} answered ({len(found)} result)", hint)


def describe_health(health: dict[str, Any]) -> str:
    """``xllama 1.8.1.1908 (api 1): tools, cached_tokens…``; the raw body for others."""
    service = health.get("service", "?")
    version = health.get("version")
    caps = health.get("capabilities")
    if not isinstance(caps, dict):
        return f"{service} {version}".strip() if version else f"{service}: {health}"
    names = ", ".join(sorted(k for k, v in caps.items() if v is True)) or "none"
    api = f" (api {health['api']})" if "api" in health else ""
    return f"{service} {version or '?'}{api}: {names}"


def run(
    cfg: ResolvedConfig,
    client_factory: Callable[[], XllamaClient],
    *,
    tcp_timeout: float = 3.0,
    probe: Callable[[str, int, float], Check] = _tcp,
    sandbox_mode: SandboxMode = "auto",
    allow_shell: Sequence[str] = (),
    web: WebSettings | None = None,
) -> list[Check]:
    checks = [
        Check("config", True, f"{cfg.base_url} (from {cfg.source})"),
        sandbox_check(sandbox_mode, allow_shell=allow_shell),
    ]
    if web is not None:
        checks.append(web_check(web))
    parts = urlsplit(cfg.base_url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    checks.append(probe(host, port, tcp_timeout))
    if not checks[-1].ok:
        return checks

    with client_factory() as client:
        try:
            health = client.health()
            checks.append(Check("health", health.get("status") == "ok", describe_health(health)))
        except EndpointNotFoundError:
            checks.append(Check("health", True, "no /health (not an xllama backend); skipped"))
        except XlrError as exc:
            checks.append(Check("health", False, str(exc), "Base URL host/port may be wrong."))
            return checks

        try:
            models = client.list_models()
        except XlrError as exc:
            checks.append(Check("models", False, str(exc), "Base URL should end in /v1."))
            return checks
        active = next((m.id for m in models if m.active), None)
        if not models:
            checks.append(
                Check(
                    "models", False, "no servable models", "Download one: xlr model pull lfm25-350m"
                )
            )
            return checks
        checks.append(Check("models", True, f"{len(models)} listed, active: {active or 'none'}"))

        chat = [m for m in models if catalog.is_chat(m.id, m.raw)]
        if not cfg.model and not chat:
            checks.append(Check("chat", False, "no chat model listed", "Pull one: xlr model pull"))
            return checks
        active_chat = next((m.id for m in chat if m.active), None)
        model = cfg.model or active_chat or chat[0].id
        start = time.monotonic()
        try:
            client.complete([{"role": "user", "content": "ping"}], model=model, max_tokens=1)
            ms = (time.monotonic() - start) * 1000
            checks.append(Check("chat", True, f"{model}: 1 token in {ms:.0f} ms"))
        except ApiBusyError:
            checks.append(
                Check("chat", True, "console busy (503): reachable, slot in use", "Retry later.")
            )
        except XlrError as exc:
            checks.append(Check("chat", False, f"{model}: {exc}"))
    return checks

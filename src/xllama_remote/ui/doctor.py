# SPDX-License-Identifier: MIT
"""``xlr doctor``: walk from configuration to a one-token chat, stopping at the
first broken layer with a hint for it."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

from xllama_remote.api.client import XllamaClient
from xllama_remote.api.config import ResolvedConfig
from xllama_remote.api.errors import ApiBusyError, EndpointNotFoundError, XlrError
from xllama_remote.harness import sandbox
from xllama_remote.harness.sandbox import SandboxMode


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


def sandbox_check(mode: SandboxMode, status: sandbox.Status | None = None) -> Check:
    """How ``run_shell`` will be confined (local; no console needed)."""
    if mode == "off":
        return Check("sandbox", True, "off: shell commands run unconfined")
    status = status or sandbox.probe()
    if status.available:
        return Check("sandbox", True, f"bubblewrap ({status.reason}): no network, cwd only")
    hint = "Install bubblewrap, or allow unprivileged user namespaces."
    if mode == "bwrap":
        return Check("sandbox", False, status.reason, hint + " run_shell refuses to run.")
    return Check("sandbox", True, f"unavailable, commands run unconfined: {status.reason}", hint)


def run(
    cfg: ResolvedConfig,
    client_factory: Callable[[], XllamaClient],
    *,
    tcp_timeout: float = 3.0,
    probe: Callable[[str, int, float], Check] = _tcp,
    sandbox_mode: SandboxMode = "auto",
) -> list[Check]:
    checks = [
        Check("config", True, f"{cfg.base_url} (from {cfg.source})"),
        sandbox_check(sandbox_mode),
    ]
    parts = urlsplit(cfg.base_url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    checks.append(probe(host, port, tcp_timeout))
    if not checks[-1].ok:
        return checks

    with client_factory() as client:
        try:
            health = client.health()
            service = health.get("service", "?")
            checks.append(Check("health", health.get("status") == "ok", f"{service}: {health}"))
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
                Check("models", False, "no servable models", "Download one: xlr pull lfm25-350m")
            )
            return checks
        checks.append(Check("models", True, f"{len(models)} listed, active: {active or 'none'}"))

        model = cfg.model or active or models[0].id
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

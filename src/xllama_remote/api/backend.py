# SPDX-License-Identifier: MIT
"""What the server behind the base URL can do.

The harness speaks OpenAI ``/v1/chat/completions`` and ``/v1/models`` to any
backend (xllama, Ollama, llama.cpp server, LM Studio, vLLM, OpenAI,
OpenRouter…). Everything else is a capability: xllama adds ``/health``,
``/api/pull``, images, training and preferences, and a single-slot ``503
busy`` worth retrying. ``backend = "auto"`` asks ``/health`` once.
"""

from __future__ import annotations

from typing import Literal

from xllama_remote.api.errors import EXIT_USAGE, XlrError

Kind = Literal["xllama", "openai"]
Capability = Literal["health", "pull", "image", "train", "prefs", "embeddings", "transcriptions"]

CAPABILITIES: dict[str, frozenset[str]] = {
    "xllama": frozenset(
        {"health", "pull", "image", "train", "prefs", "embeddings", "transcriptions"}
    ),
    "openai": frozenset({"embeddings", "transcriptions"}),
}


class UnsupportedError(XlrError):
    """The configured backend does not offer this feature."""

    exit_code = EXIT_USAGE


def supports(kind: str, capability: Capability) -> bool:
    return capability in CAPABILITIES.get(kind, frozenset())


def require(kind: str, capability: Capability, command: str) -> None:
    if not supports(kind, capability):
        raise UnsupportedError(
            f"`{command}` needs an xllama console; this profile's backend is {kind!r}."
        )


# /health capability names (xllama #572) mapped to xlr's capability names.
HEALTH_CAPABILITIES = {
    "pull": "pull",
    "images": "image",
    "training_status": "train",
    "preferences": "prefs",
    "embeddings": "embeddings",
    "transcriptions": "transcriptions",
}


def from_health(body: dict[str, object]) -> frozenset[str] | None:
    """Capabilities the server reports, or None for servers that predate them."""
    caps = body.get("capabilities")
    if not isinstance(caps, dict):
        return None
    found = {ours for theirs, ours in HEALTH_CAPABILITIES.items() if caps.get(theirs) is True}
    return frozenset(found | {"health"})


def require_in(
    capabilities: frozenset[str], kind: str, capability: Capability, command: str
) -> None:
    if capability not in capabilities:
        if kind != "xllama":
            require(kind, capability, command)
        raise UnsupportedError(
            f"`{command}` is not available on this backend ({kind}); the server does not "
            f"report the {capability!r} capability."
        )

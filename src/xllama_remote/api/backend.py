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
Capability = Literal["health", "pull", "image", "train", "prefs", "embeddings"]

CAPABILITIES: dict[str, frozenset[str]] = {
    "xllama": frozenset({"health", "pull", "image", "train", "prefs", "embeddings"}),
    "openai": frozenset({"embeddings"}),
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

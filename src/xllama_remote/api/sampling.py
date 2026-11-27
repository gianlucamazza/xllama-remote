# SPDX-License-Identifier: MIT
"""Sampling settings, and which of them a server accepts (ADR 0002, decision 5).

A model's settings (model card, ``[models."<id>"]``) are one
:class:`Sampling` value. A request carries only the fields the server
accepts: xllama lists them in ``/health`` ``sampling`` (xllama #609); any
other server, or an xllama that predates the list, gets the OpenAI chat
fields (:data:`STANDARD`). ``top_k`` and ``repetition_penalty`` are not
OpenAI fields: the OpenAI API rejects them and other servers spell them
differently, so they are sent only where a server says it takes them.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

# OpenAI chat completions; every backend xlr talks to accepts these.
STANDARD: frozenset[str] = frozenset({"temperature", "top_p", "seed"})


@dataclass(frozen=True)
class Sampling:
    """None = the server's default."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None

    def values(self) -> dict[str, Any]:
        """The fields that are set, by request name."""
        return {
            f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None
        }

    def split(self, accepted: frozenset[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        """(sent, dropped): the set fields the server accepts, and the rest."""
        values = self.values()
        return (
            {k: v for k, v in values.items() if k in accepted},
            {k: v for k, v in values.items() if k not in accepted},
        )


def accepted_from_health(body: dict[str, object]) -> frozenset[str] | None:
    """The sampling fields a ``/health`` body lists, or None when it lists none."""
    listed = body.get("sampling")
    if not isinstance(listed, list) or not all(isinstance(x, str) for x in listed):
        return None
    return frozenset(listed)

# SPDX-License-Identifier: MIT
"""The local runtime daemon (ADR 0001, issues #38–#47).

``xlr daemon start`` serves HTTP on a loopback address. Every request needs the
bearer token from :mod:`.auth`; requests whose ``Host`` or ``Origin`` is not
this daemon are refused (DNS rebinding). The daemon protects its own endpoint
only: the xllama LAN API it talks to stays plain HTTP without authentication.

Starlette and Uvicorn come from the optional ``[daemon]`` extra.
"""

from __future__ import annotations

INSTALL_HINT = "The daemon needs the optional server: uv tool install 'xllama-remote[daemon]'"
DEFAULT_PORT = 8434  # not the console LAN API's 11434

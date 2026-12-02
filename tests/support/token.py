"""A daemon token file holding a known token, for building the ASGI app."""

from __future__ import annotations

import os
from pathlib import Path

from xllama_remote.daemon import auth


def write_token(path: Path, value: str) -> None:
    """Replace ``path`` with a private file holding ``value``, as rotate does."""
    temp = path.with_name(f".{path.name}.new")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        fh.write(value + "\n")
    os.replace(temp, path)


def token_file(value: str, path: Path | None = None) -> auth.TokenFile:
    """A :class:`auth.TokenFile` holding ``value``, by default at the token
    path tests/conftest.py gives every test (under its tmp_path)."""
    path = path or auth.default_path()
    write_token(path, value)
    return auth.TokenFile(path)

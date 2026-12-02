# SPDX-License-Identifier: MIT
"""Replace a file in one step, so a reader never sees half of it."""

from __future__ import annotations

import contextlib
import os
import secrets
import stat
from collections.abc import Callable
from pathlib import Path

# POSIX: the temporary file is made, renamed and removed through a handle on
# the folder, so it stays in the folder that was opened even if a path
# component is swapped meanwhile. Elsewhere (Windows) through paths.
# os.replace takes directory handles wherever os.rename does.
DIR_HANDLES = {os.open, os.rename, os.unlink, os.stat, os.chmod} <= os.supports_dir_fd

# Whether permission bits are enforced here. POSIX: a file's mode decides who
# reads it. Windows keeps only a read-only flag (access is the folder's ACL):
# modes are still set, and mean nothing there.
POSIX_MODES = os.name == "posix"


def replace_file(
    path: Path,
    data: bytes,
    *,
    mode: int | None = 0o600,
    verify: Callable[[], None] | None = None,
) -> None:
    """Write ``data`` to a temporary file in ``path``'s folder, flush it to
    disk and rename it over ``path``. Interrupted at any point, ``path`` holds
    either its old contents or all of ``data``, never part of it.

    The new file keeps the old one's permission bits; a new file gets
    ``mode``, or with ``mode=None`` what creating it would give (0o666 less
    the umask). Two writers never share the temporary file (each gets its
    own name); the last rename wins.

    ``verify`` runs before the temporary file is made and again just before
    the rename, and whatever it raises stops the write with ``path`` as it
    was. Just before the rename, the folder written in must also still be
    the one ``path`` names, else :class:`FileNotFoundError`."""
    if verify is not None:
        verify()
    folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY) if DIR_HANDLES else None
    name = path.name if folder is not None else str(path)
    temp = f".{path.name}.{secrets.token_hex(4)}.tmp"
    if folder is None:
        temp = str(path.with_name(temp))
    created = False
    try:
        # O_EXCL: never through a symlink or onto a file someone else made.
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(temp, flags, 0o666 if mode is None else 0o600, dir_fd=folder)
        created = True
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            keep: int | None = stat.S_IMODE(os.stat(name, dir_fd=folder).st_mode)
        except FileNotFoundError:
            keep = mode
        if keep is not None:
            os.chmod(temp, keep, dir_fd=folder)
        if verify is not None:
            verify()
        if folder is not None and not os.path.samestat(os.fstat(folder), os.stat(path.parent)):
            raise FileNotFoundError(f"{path.parent} was moved while {path.name} was written")
        os.replace(temp, name, src_dir_fd=folder, dst_dir_fd=folder)
        created = False
    finally:
        if created:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temp, dir_fd=folder)
        if folder is not None:
            os.close(folder)

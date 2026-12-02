# SPDX-License-Identifier: MIT
"""Replace a file in one step, so a reader never sees half of it."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

# Whether permission bits are enforced here. POSIX: a file's mode decides who
# reads it. Windows keeps only a read-only flag (access is the folder's ACL):
# modes are still set, and mean nothing there.
POSIX_MODES = os.name == "posix"


def replace_file(path: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Write ``data`` to a temporary file in ``path``'s folder, flush it to
    disk and rename it over ``path``. The new file keeps the old one's
    permission bits; a new file gets ``mode``. Two writers never share the
    temporary file (each gets its own name); the last rename wins."""
    temp: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp, stat.S_IMODE(path.stat().st_mode) if path.exists() else mode)
        os.replace(temp, path)
        temp = None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

# SPDX-License-Identifier: MIT
"""Real ``xlr`` processes with directories of their own, on any OS.

platformdirs reads ``XDG_*`` on Linux and macOS and ``WIN_PD_OVERRIDE_*`` on
Windows; both are set, so a process never touches the real config, data or
runtime folders. A daemon is stopped the way this OS can ask another process
to stop: a signal on POSIX, Ctrl+Break on Windows (its own process group, so
the test runner is not interrupted too)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

WINDOWS = os.name == "nt"
# Started in its own process group on Windows: Ctrl+Break reaches only it.
NEW_GROUP: dict[str, Any] = (
    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {}
)
# What stops a daemon from outside (daemon/server.py handles each one).
STOP_SIGNALS: tuple[str, ...] = (
    ("CTRL_BREAK_EVENT",) if WINDOWS else ("SIGTERM", "SIGINT", "SIGHUP")
)
STOP = STOP_SIGNALS[0]


def dirs(root: Path) -> dict[str, str]:
    """Config, data, cache, state and runtime folders under ``root``."""
    (root / "run").mkdir(mode=0o700, exist_ok=True)
    return {
        "XDG_CONFIG_HOME": str(root / "cfg"),
        "XDG_RUNTIME_DIR": str(root / "run"),
        "XDG_DATA_HOME": str(root / "data"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_STATE_HOME": str(root / "state"),
        "WIN_PD_OVERRIDE_APPDATA": str(root / "roaming"),
        "WIN_PD_OVERRIDE_LOCAL_APPDATA": str(root / "local"),
    }


def daemon_files(env: dict[str, str]) -> tuple[Path, Path]:
    """The daemon's state file and token file as a process with ``env`` sees them."""
    code = (
        "from xllama_remote.daemon import auth, state\n"
        "print(state.default_dir() / 'daemon.json')\n"
        "print(auth.default_path())\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return Path(out[0]), Path(out[1])


def stop(proc: subprocess.Popen[Any], name: str = STOP) -> None:
    proc.send_signal(getattr(signal, name))

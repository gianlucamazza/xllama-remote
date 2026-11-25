# SPDX-License-Identifier: MIT
"""OS sandbox for ``run_shell`` on Linux, with bubblewrap.

The permission engine decides *whether* a command runs; the sandbox limits
*what it can reach* once it does, because an approved ``make`` or
``npm test`` can still run anything. Same tool and shape as Claude Code's
and Flatpak's Linux sandboxes. Inside it:

* the filesystem is read-only, except the working directory;
* the home directory, ``/run/user/<uid>`` (agent and keyring sockets) and
  ``/tmp`` are empty tmpfs, so keys, tokens and other projects are not
  visible; the working directory is mounted back on top;
* inside the working directory, protected entries (``.git``, ``.xlr``…) are
  read-only and secret stores (``.env*``, ``.ssh``…) are hidden, matching
  the rules the file tools follow;
* there is no network (``--unshare-all``), and the environment is reduced
  to a short allowlist, so API keys in the parent environment do not leak;
* the process tree dies with xlr (``--die-with-parent``) and cannot reach
  the terminal (``--new-session``).

``sandbox = "auto"`` (default) uses it when bubblewrap works here and runs
commands unconfined otherwise, with a notice; ``"bwrap"`` refuses to run
without it; ``"off"`` never uses it.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SandboxMode = Literal["auto", "bwrap", "off"]
MODES: tuple[SandboxMode, ...] = ("auto", "bwrap", "off")
ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ", "USER", "LOGNAME", "SHELL")
# Directories not searched for protected entries (large, never hold them).
SKIP_WALK = {"node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".ruff_cache", ".tox"}


class SandboxUnavailable(RuntimeError):
    """``sandbox = "bwrap"`` was asked for but cannot run here."""


@dataclass(frozen=True)
class Status:
    available: bool
    reason: str  # why not, or the bwrap path


@functools.cache
def probe() -> Status:
    """Whether bubblewrap can create a sandbox here (cached per process).

    It can be installed and still fail, e.g. where unprivileged user
    namespaces are disabled (some containers, Ubuntu's AppArmor policy)."""
    if not sys.platform.startswith("linux"):
        return Status(False, f"bubblewrap is Linux-only (this is {sys.platform})")
    exe = shutil.which("bwrap")
    if exe is None:
        return Status(False, "bwrap is not installed (package: bubblewrap)")
    try:
        proc = subprocess.run(
            [exe, "--ro-bind", "/", "/", "--unshare-all", "--die-with-parent", "true"],
            capture_output=True,
            text=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Status(False, f"bwrap failed to start: {exc}")
    if proc.returncode != 0:
        detail = proc.stderr.strip().splitlines()[-1:] or [f"exit {proc.returncode}"]
        return Status(False, f"bwrap cannot create a sandbox here: {detail[0]}")
    return Status(True, exe)


def active(mode: SandboxMode) -> bool:
    """Whether commands run confined; raises if ``mode`` demands it and it can't."""
    if mode == "off":
        return False
    status = probe()
    if mode == "bwrap" and not status.available:
        raise SandboxUnavailable(f'sandbox = "bwrap" but {status.reason}')
    return status.available


def _protected_entries(
    cwd: Path, no_write: Iterable[str], no_read: Iterable[str]
) -> tuple[list[Path], list[Path]]:
    """Entries under ``cwd`` to make read-only and to hide, by name."""
    from xllama_remote.harness.permissions import protected_part

    no_write, no_read = tuple(no_write), tuple(no_read)
    readonly: list[Path] = []
    hidden: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(cwd):
        base = Path(dirpath)
        keep = []
        for name in [*dirnames, *filenames]:
            path = base / name
            if protected_part((name,), no_read):
                hidden.append(path)
            elif protected_part((name,), no_write):
                readonly.append(path)
            elif name in dirnames and name not in SKIP_WALK and not path.is_symlink():
                keep.append(name)
        dirnames[:] = keep  # never descend into what is masked or skipped
    return readonly, hidden


def command(
    shell_command: str,
    cwd: Path,
    *,
    protected_dirs: Iterable[Path] = (),
    no_write: Iterable[str],
    no_read: Iterable[str],
    exe: str = "bwrap",
    home: Path | None = None,
    uid: int | None = None,
    environ: dict[str, str] | None = None,
) -> list[str]:
    """The bwrap argv that runs ``shell_command`` confined to ``cwd``."""
    cwd = cwd.resolve()
    home = (home or Path.home()).resolve()
    uid = os.getuid() if uid is None else uid
    env = os.environ if environ is None else environ
    argv = [exe, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    run_user = Path(f"/run/user/{uid}")
    if run_user.is_dir():
        argv += ["--tmpfs", str(run_user)]
    argv += ["--tmpfs", str(home), "--bind", str(cwd), str(cwd)]
    if home != cwd and cwd in home.parents:
        argv += ["--tmpfs", str(home)]  # cwd contains home: keep home hidden
    for root in protected_dirs:
        root = root.resolve()
        if root.is_dir() and (root == cwd or cwd in root.parents):
            argv += ["--tmpfs", str(root)]
    readonly, hidden = _protected_entries(cwd, no_write, no_read)
    for path in readonly:
        argv += ["--ro-bind", str(path), str(path)]
    for path in hidden:
        if path.is_dir():
            argv += ["--tmpfs", str(path)]
        else:
            argv += ["--ro-bind", "/dev/null", str(path)]
    argv += ["--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
    for name in ENV_ALLOW:
        if name in env:
            argv += ["--setenv", name, env[name]]
    argv += ["--setenv", "HOME", str(home), "--chdir", str(cwd), "/bin/sh", "-c", shell_command]
    return argv

# SPDX-License-Identifier: MIT
"""OS sandbox for ``run_shell`` on Linux, with bubblewrap.

The permission engine decides *whether* a command runs; the sandbox limits
*what it can reach* once it does, because an approved ``make`` or
``npm test`` can still run anything. Same tool and shape as Claude Code's
and Flatpak's Linux sandboxes. Inside it:

* only system directories (``/usr``, ``/etc``, ``/opt``, ``/var``…) are
  visible, read-only; home, ``/srv``, ``/mnt``, ``/media`` and other
  projects are not there at all. ``/tmp``, ``/var/tmp`` and ``/run`` are
  empty, so no host Unix socket (Docker, D-Bus, ssh-agent, keyrings) can
  be reached;
* the working directory is mounted read-write, plus any ``sandbox_read``
  paths read-only (e.g. ``~/.local/share/uv`` for a uv-managed Python);
* inside the working directory, protected entries (``.git``, ``.xlr``…) are
  read-only and secret stores (``.env*``, ``.ssh``…) are unreadable (the
  target when the entry is a symlink), matching the file tools' rules;
* there is no network (``--unshare-all``), and the environment is reduced
  to a short allowlist, so API keys in the parent environment do not leak;
* the process tree dies with xlr (``--die-with-parent``) and cannot reach
  the terminal (``--new-session``).

Limits: protected entries are found when the command starts, skipping
``SKIP_WALK`` directories, so a file the command creates is not masked;
and whatever the command writes in the working directory stays there for
later tools and for you (a ``Makefile``, an ``.envrc``). A working directory
that is ``/``, your home or contains it is refused: it would expose home.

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
# Top-level directories mounted read-only (symlinks such as /bin -> usr/bin kept).
SYSTEM_DIRS = ("usr", "bin", "sbin", "lib", "lib32", "lib64", "libx32", "etc", "opt", "var", "sys")
# Emptied even though their parent is visible: shared temp and runtime sockets.
EMPTIED = ("/tmp", "/var/tmp", "/run")


class SandboxUnavailable(RuntimeError):
    """``sandbox = "bwrap"`` was asked for but cannot run here."""


class SandboxRefused(RuntimeError):
    """The working directory cannot be confined without exposing home."""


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


def _inside(path: Path, roots: Iterable[Path]) -> bool:
    return any(path == r or r in path.parents for r in roots)


def command(
    shell_command: str,
    cwd: Path,
    *,
    protected_dirs: Iterable[Path] = (),
    no_write: Iterable[str],
    no_read: Iterable[str],
    read_paths: Iterable[Path] = (),
    exe: str = "bwrap",
    home: Path | None = None,
    root: Path = Path("/"),
    environ: dict[str, str] | None = None,
) -> list[str]:
    """The bwrap argv that runs ``shell_command`` confined to ``cwd``.

    Raises :class:`SandboxRefused` for a working directory that contains home."""
    cwd = cwd.resolve()
    home = (home or Path.home()).resolve()
    env = os.environ if environ is None else environ
    if cwd == home or cwd in home.parents:
        raise SandboxRefused(f"won't sandbox in {cwd}: it is or contains your home directory")
    argv = [exe]
    for name in SYSTEM_DIRS:
        path = root / name
        if path.is_symlink():
            argv += ["--symlink", os.readlink(path), f"/{name}"]
        elif path.is_dir():
            argv += ["--ro-bind", str(path), f"/{name}"]
    argv += ["--dev", "/dev", "--proc", "/proc"]
    for emptied in EMPTIED:
        if not (root / emptied.lstrip("/")).is_symlink():
            argv += ["--tmpfs", emptied]
    argv += ["--tmpfs", str(home)]  # an empty, writable $HOME
    extra = [p.expanduser().resolve() for p in read_paths]
    for path in extra:
        if path.exists():
            argv += ["--ro-bind", str(path), str(path)]
    argv += ["--bind", str(cwd), str(cwd)]
    for path in protected_dirs:
        path = path.resolve()
        if path.is_dir() and _inside(path, [cwd]):
            argv += ["--tmpfs", str(path)]
    visible = [cwd, *extra, *(root / name for name in SYSTEM_DIRS)]
    readonly, hidden = _protected_entries(cwd, no_write, no_read)
    for path in readonly:
        # bwrap cannot mount onto a symlink: protect what it points to, if visible.
        target = path.resolve() if path.is_symlink() else path
        if target.exists() and _inside(target, [cwd]):
            argv += ["--ro-bind", str(target), str(target)]
    for path in hidden:
        target = path.resolve() if path.is_symlink() else path
        if not target.exists() or not _inside(target, visible):
            continue  # dangling, or outside what the sandbox shows anyway
        if target.is_dir():
            argv += ["--tmpfs", str(target)]
        else:
            argv += ["--ro-bind", "/dev/null", str(target)]
    argv += ["--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
    for name in ENV_ALLOW:
        if name in env:
            argv += ["--setenv", name, env[name]]
    argv += ["--setenv", "HOME", str(home), "--chdir", str(cwd), "/bin/sh", "-c", shell_command]
    return argv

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
  paths read-only (e.g. ``~/.local/share/uv`` for a uv-managed Python).
  A read path that is ``/``, home, contains home or is a secret store is
  refused;
* inside the working directory, protected entries (``.git``, ``.xlr``…) are
  read-only and secret stores (``.env*``, ``.ssh``…) are unreadable (the
  target when the entry is a symlink), matching the file tools' rules.
  Secret stores inside read paths are unreadable too;
* there is no network (``--unshare-all``), and the environment is reduced
  to a short allowlist, so API keys in the parent environment do not leak;
* the process tree dies with xlr (``--die-with-parent``) and cannot reach
  the terminal (``--new-session``).

Limits: protected entries are found when the command starts, skipping
``SKIP_WALK`` directories, so a file the command creates is not masked.
The working directory is searched before every command (a command can
create entries there) and refused past ``WALK_LIMIT`` entries, which would
make every command slow; read paths cannot change from inside, so they are
searched once per process, up to ``READ_WALK_LIMIT``;
and whatever the command writes in the working directory stays there for
later tools and for you (a ``Makefile``, an ``.envrc``). A working directory
that is ``/``, your home or contains it is refused: it would expose home.

``sandbox = "auto"`` (default) uses it when bubblewrap works here and runs
commands unconfined otherwise, with a notice on the turn's event stream
(and, for the daemon process, on its stderr); ``"bwrap"`` refuses to run
without it; ``"off"`` never uses it. ``allow_shell`` (commands that run
without asking) needs the sandbox under ``auto``: without one the config is
refused (:func:`allow_shell_refusal`), so no command runs both unattended and
unconfined unless ``"off"`` says so.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SandboxMode = Literal["auto", "bwrap", "off"]
MODES: tuple[SandboxMode, ...] = ("auto", "bwrap", "off")
ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ", "USER", "LOGNAME", "SHELL")
# Directories not searched for protected entries (large, never hold them).
SKIP_WALK = {
    *("node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".ruff_cache", ".tox"),
    *("target", ".gradle", ".next", ".cache"),
}
# Entries searched for protected names: before each command in the working
# directory (0.7 s per 50 000 on a laptop SSD), once per process in read paths.
WALK_LIMIT = 50_000
READ_WALK_LIMIT = 250_000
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


@dataclass(frozen=True)
class Confinement:
    """How ``run_shell`` runs in this process, as a client shows it."""

    confined: bool
    reason: str | None = None  # why not, when not confined
    refused: bool = False  # ``sandbox = "bwrap"`` without one: commands fail, none runs

    def as_json(self) -> dict[str, object]:
        return {"confined": self.confined, "reason": self.reason, "refused": self.refused}

    @classmethod
    def from_json(cls, raw: object) -> Confinement | None:
        """The daemon's ``shell`` state field; None when absent or malformed."""
        if not isinstance(raw, dict) or not isinstance(raw.get("confined"), bool):
            return None
        reason = raw.get("reason")
        return cls(
            raw["confined"],
            reason if isinstance(reason, str) else None,
            raw.get("refused") is True,
        )


def confinement(mode: SandboxMode) -> Confinement:
    """Whether shell commands run confined under ``mode`` here, and if not, why."""
    if mode == "off":
        return Confinement(False, 'sandbox = "off"')
    status = probe()
    if status.available:
        return Confinement(True)
    if mode == "bwrap":
        return Confinement(False, f'sandbox = "bwrap" but {status.reason}', refused=True)
    return Confinement(False, status.reason)


def unconfined_notice(mode: SandboxMode) -> str | None:
    """When ``auto`` and bubblewrap cannot run here: the notice for clients.

    ``None`` when confined, when ``off`` (explicit), or when ``bwrap`` would
    refuse instead. The same wording goes on the turn's event stream (TUI,
    ``xlr run``, the web client) and, for a daemon process, on its stderr.
    """
    if mode != "auto":
        return None
    state = confinement(mode)
    if state.confined:
        return None
    return (
        f"shell commands run without an OS sandbox ({state.reason}); "
        'set [agent] sandbox = "off" to silence this or "bwrap" to require it.'
    )


def allow_shell_refusal(
    mode: SandboxMode, allow_shell: Sequence[str], status: Status | None = None
) -> str | None:
    """Why ``allow_shell`` cannot be used with ``mode`` here, or None.

    A matching command runs without asking. Under ``auto`` with no sandbox it
    would also run unconfined, so the config is refused before any command.
    ``off`` runs every command unconfined on purpose, and ``bwrap`` refuses to
    run any, so both keep ``allow_shell``."""
    if mode != "auto" or not allow_shell:
        return None
    status = status or probe()
    if status.available:
        return None
    return (
        "allow_shell runs matching commands without asking, but there is no OS sandbox "
        f'for sandbox = "auto" ({status.reason}), so they would also run unconfined. '
        'Make bubblewrap work, remove allow_shell, or set sandbox = "off" to run '
        "them unconfined on purpose."
    )


def _protected_entries(
    top: Path, no_write: Iterable[str], no_read: Iterable[str], *, limit: int
) -> tuple[list[Path], list[Path]]:
    """Entries under ``top`` to make read-only and to hide, by name.

    Raises :class:`SandboxRefused` past ``limit`` entries."""
    from xllama_remote.harness.permissions import protected_part

    no_write, no_read = tuple(no_write), tuple(no_read)
    readonly: list[Path] = []
    hidden: list[Path] = []
    seen = 0
    for dirpath, dirnames, filenames in os.walk(top):
        base = Path(dirpath)
        keep = []
        seen += len(dirnames) + len(filenames)
        if seen > limit:
            raise SandboxRefused(
                f"won't sandbox in {top}: more than {limit:,} entries to check for "
                "secrets before each command; use a narrower --cwd (or sandbox_read path)"
            )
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


@functools.cache
def _read_path_secrets(path: Path, no_read: tuple[str, ...]) -> tuple[Path, ...]:
    """Secret stores under a read-only path: a command cannot add any, so once."""
    return tuple(_protected_entries(path, (), no_read, limit=READ_WALK_LIMIT)[1])


def _inside(path: Path, roots: Iterable[Path]) -> bool:
    return any(path == r or r in path.parents for r in roots)


def check_read_paths(
    paths: Iterable[Path], *, no_read: Iterable[str], home: Path | None = None
) -> list[Path]:
    """``sandbox_read`` paths, resolved; refuses any that would expose home or a secret store."""
    from xllama_remote.harness.permissions import protected_part

    home = (home or Path.home()).resolve()
    no_read = tuple(no_read)
    resolved = []
    for raw in paths:
        path = raw.expanduser().resolve()
        if path == home or path in home.parents:
            raise SandboxRefused(f"sandbox_read {raw}: it is or contains your home directory")
        if hit := protected_part(path.parts, no_read):
            raise SandboxRefused(f"sandbox_read {raw}: {hit} is a secret store")
        resolved.append(path)
    return resolved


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
    no_read = tuple(no_read)
    extra = check_read_paths(read_paths, no_read=no_read, home=home)
    for path in extra:
        if path.exists():
            argv += ["--ro-bind", str(path), str(path)]
    argv += ["--bind", str(cwd), str(cwd)]
    for path in protected_dirs:
        path = path.resolve()
        if path.is_dir() and _inside(path, [cwd]):
            argv += ["--tmpfs", str(path)]
    visible = [cwd, *extra, *(root / name for name in SYSTEM_DIRS)]
    readonly, hidden = _protected_entries(cwd, no_write, no_read, limit=WALK_LIMIT)
    for path in extra:
        if path.is_dir():
            hidden += _read_path_secrets(path, no_read)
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

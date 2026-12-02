"""Shared fixtures. Console addresses are `.invalid` hosts — never a real console."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

BASE_URL = "http://xbox.invalid:11434/v1"


def needs(available: bool, reason: str, *, required_by: str) -> pytest.MarkDecorator:
    """Mark a test that needs a host tool (bwrap, node).

    Without it the test is skipped, unless the environment variable
    ``required_by`` is ``1``: then it fails, so CI cannot pass by skipping."""
    return pytest.mark.needs(available=available, reason=reason, required_by=required_by)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "needs(available, reason, required_by): see needs()")


def pytest_runtest_setup(item: pytest.Item) -> None:
    for mark in item.iter_markers("needs"):
        if mark.kwargs["available"]:
            continue
        reason, env = mark.kwargs["reason"], mark.kwargs["required_by"]
        if os.environ.get(env) == "1":
            pytest.fail(f"{reason} (required by {env}=1)", pytrace=False)
        pytest.skip(reason)


def cli_output(result: Result) -> str:
    """Stdout plus stderr, for assertions that cover `_fail` messages."""
    stdout = result.stdout or ""
    stderr = getattr(result, "stderr", None) or ""
    if stderr and stderr not in stdout:
        return stdout + stderr
    return result.output or stdout


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Keep tests off the real user config directory and require an explicit URL."""
    path = tmp_path / "config.toml"
    monkeypatch.setattr("xllama_remote.api.config.config_file_path", lambda: path)
    monkeypatch.delenv("XLR_BASE_URL", raising=False)
    monkeypatch.delenv("XLR_PROFILE", raising=False)
    monkeypatch.delenv("XLR_MODEL", raising=False)
    monkeypatch.delenv("XLR_API_KEY", raising=False)
    monkeypatch.setenv("XLR_BACKEND", "xllama")
    monkeypatch.setenv("XLR_OFFLINE", "1")  # never fetch models.dev in tests
    monkeypatch.setenv("XLR_TRUST", "1")  # workspace trust has its own tests
    monkeypatch.setenv("XLR_WAIT", "0")  # no real backoff sleeps in tests
    monkeypatch.setattr(
        "xllama_remote.harness.sessions.default_root", lambda: tmp_path / "sessions"
    )
    # The daemon's token and running-instance files.
    monkeypatch.setattr("xllama_remote.daemon.auth.default_path", lambda: tmp_path / "daemon-token")
    monkeypatch.setattr("xllama_remote.daemon.state.default_dir", lambda: tmp_path / "run")
    monkeypatch.setattr("xllama_remote.ui.logfile.log_path", lambda: tmp_path / "log" / "xlr.log")
    monkeypatch.setattr("xllama_remote.ui.history.history_path", lambda: tmp_path / "history")
    yield path


# What rich, prompt_toolkit and xlr's output read to pick colour, width and
# terminal behaviour. Rich forces colour for any non-empty FORCE_COLOR, "0"
# included, and TERM=dumb turns off the transient marks, so a contributor's
# shell would otherwise decide what the rendering tests see.
TERMINAL_ENV = (
    *("FORCE_COLOR", "NO_COLOR", "CLICOLOR_FORCE", "TERM", "COLORTERM"),
    *("TTY_COMPATIBLE", "TTY_INTERACTIVE", "PROMPT_TOOLKIT_COLOR_DEPTH"),
    *("JUPYTER_COLUMNS", "JUPYTER_LINES"),
)


@pytest.fixture(autouse=True)
def neutral_terminal_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts from the same terminal settings, whatever the caller's.

    A test that needs one (``NO_COLOR``, ``TERM=dumb``) sets it itself. The
    size is pinned too: rich asks the real terminal on fds 0-2 otherwise."""
    for name in TERMINAL_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("LINES", "24")


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("XLR_BASE_URL", BASE_URL)
    monkeypatch.setenv("XLR_MODEL", "lfm25-350m")
    return BASE_URL

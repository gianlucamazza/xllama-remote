"""Shared fixtures. Console addresses are `.invalid` hosts — never a real console."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

BASE_URL = "http://xbox.invalid:11434/v1"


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
    yield path


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("XLR_BASE_URL", BASE_URL)
    monkeypatch.setenv("XLR_MODEL", "lfm25-350m")
    return BASE_URL

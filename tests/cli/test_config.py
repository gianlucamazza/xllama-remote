"""Config precedence: CLI flag > XLR_BASE_URL > config file. No baked-in host."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.conftest import cli_output
from xllama_remote.api.atomic import POSIX_MODES
from xllama_remote.api.config import (
    ENV_BASE_URL,
    MISSING_BASE_URL,
    normalize_base_url,
    resolve,
    write_base_url,
)
from xllama_remote.api.errors import ConfigError
from xllama_remote.cli import app

FILE_URL = "http://from-file.invalid:11434/v1"
ENV_URL = "http://from-env.invalid:11434/v1"
FLAG_URL = "http://from-flag.invalid:11434/v1"


def test_flag_beats_env_and_file(isolated_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolated_config.write_text(f'base_url = "{FILE_URL}"\n', encoding="utf-8")
    monkeypatch.setenv(ENV_BASE_URL, ENV_URL)
    resolved = resolve(FLAG_URL, None, config_path=isolated_config)
    assert resolved.base_url == FLAG_URL
    assert resolved.source == "flag"


def test_env_beats_file(isolated_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolated_config.write_text(f'base_url = "{FILE_URL}"\n', encoding="utf-8")
    monkeypatch.setenv(ENV_BASE_URL, ENV_URL)
    resolved = resolve(config_path=isolated_config)
    assert resolved.base_url == ENV_URL
    assert resolved.source == "env"


def test_file_is_used_when_flag_and_env_are_absent(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolated_config.write_text(f'base_url = "{FILE_URL}"\n', encoding="utf-8")
    monkeypatch.delenv(ENV_BASE_URL, raising=False)
    resolved = resolve(config_path=isolated_config)
    assert resolved.base_url == FILE_URL
    assert resolved.source == "file"


def test_missing_base_url_raises_without_default_host(isolated_config: Path) -> None:
    with pytest.raises(ConfigError, match="No LAN API base URL") as exc:
        resolve(config_path=isolated_config)
    assert "<console-ip>" in str(exc.value)
    assert MISSING_BASE_URL in str(exc.value)


def test_normalize_appends_v1_when_only_host_and_port_are_given() -> None:
    assert normalize_base_url("http://xbox.invalid:11434") == "http://xbox.invalid:11434/v1"


def test_normalize_keeps_existing_v1_path() -> None:
    assert normalize_base_url("http://xbox.invalid:11434/v1/") == "http://xbox.invalid:11434/v1"


def test_normalize_rejects_empty_and_non_http() -> None:
    with pytest.raises(ConfigError, match="empty"):
        normalize_base_url("  ")
    with pytest.raises(ConfigError, match="http"):
        normalize_base_url("xbox.invalid:11434")


def test_cli_config_show_and_set(runner: CliRunner, isolated_config: Path) -> None:
    missing = runner.invoke(app, ["config"], catch_exceptions=False)
    assert missing.exit_code == 2
    assert "No LAN API base URL" in cli_output(missing)

    saved = runner.invoke(
        app, ["config", "set", "http://xbox.invalid:11434"], catch_exceptions=False
    )
    assert saved.exit_code == 0
    assert "http://xbox.invalid:11434/v1" in saved.output
    assert isolated_config.is_file()
    shown = runner.invoke(app, ["config"], catch_exceptions=False)
    assert shown.exit_code == 0
    assert "http://xbox.invalid:11434/v1" in shown.output
    assert "config file" in shown.output.lower()


def test_cli_flag_beats_env(runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_BASE_URL, ENV_URL)
    result = runner.invoke(app, ["--base-url", FLAG_URL, "config"], catch_exceptions=False)
    assert result.exit_code == 0
    assert FLAG_URL in result.output
    assert "--base-url flag" in result.output


def test_write_base_url_roundtrip(isolated_config: Path) -> None:
    path = write_base_url("http://xbox.invalid:11434/v1", config_path=isolated_config)
    resolved = resolve(config_path=path)
    assert resolved.base_url == "http://xbox.invalid:11434/v1"
    assert resolved.source == "file"


def test_profile_from_env_and_default(isolated_config: Path) -> None:
    from xllama_remote.api.config import resolve, save_profile

    save_profile("a", "http://a.invalid:11434", model="lfm25-350m", config_path=isolated_config)
    save_profile("b", "http://b.invalid:11434", make_default=True, config_path=isolated_config)
    assert resolve(config_path=isolated_config, environ={}).base_url.startswith("http://b.")
    got = resolve(config_path=isolated_config, environ={"XLR_PROFILE": "a"})
    assert (got.base_url, got.source, got.model) == (
        "http://a.invalid:11434/v1",
        "profile",
        "lfm25-350m",
    )
    flag = resolve(FLAG_URL, "a", config_path=isolated_config, environ={})
    # The profile's model belongs to the profile's server, not to --base-url.
    assert flag.source == "flag" and flag.model is None
    forced = resolve(FLAG_URL, "a", config_path=isolated_config, environ={"XLR_MODEL": "m"})
    assert forced.model == "m"
    with pytest.raises(ConfigError, match="Unknown profile"):
        resolve(None, "zzz", config_path=isolated_config, environ={})


def test_write_base_url_keeps_profiles(isolated_config: Path) -> None:
    from xllama_remote.api.config import load_file, save_profile

    save_profile("a", "http://a.invalid:11434", config_path=isolated_config)
    write_base_url("http://c.invalid:11434", config_path=isolated_config)
    data = load_file(isolated_config)
    assert "a" in data["profiles"]
    assert data["base_url"] == "http://c.invalid:11434/v1"


def test_catalog_context_sizes() -> None:
    from xllama_remote.api import catalog

    assert catalog.n_ctx("phi4-mini") == 4096
    assert catalog.n_ctx("embed-nomic-v2-moe") == 512
    assert catalog.n_ctx("unknown") == 2048
    assert catalog.n_ctx(None) == 2048
    assert catalog.tools_validated("lfm25-350m")
    assert not catalog.tools_validated("phi4-mini")


def test_config_tools_updates_only_the_preference(runner: CliRunner, isolated_config: Path) -> None:
    isolated_config.write_text('[agent]\nsandbox = "bwrap"\n')
    assert runner.invoke(app, ["config", "tools"]).stdout.strip() == "read"
    result = runner.invoke(app, ["config", "tools", "auto"])
    assert result.exit_code == 0 and result.stdout.strip() == "auto"
    original = isolated_config.read_bytes()
    assert b'sandbox = "bwrap"' in original
    assert runner.invoke(app, ["config", "tools", "unknown"]).exit_code == 2
    assert isolated_config.read_bytes() == original


def test_simultaneous_trust_updates_keep_each_folder(isolated_config: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from xllama_remote.api.config import trust_dir, trusted_dirs

    folders = [isolated_config.parent / str(i) for i in range(10)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda folder: trust_dir(folder, config_path=isolated_config), folders))
    assert set(trusted_dirs(config_path=isolated_config)) == set(folders)


def test_failed_config_replace_keeps_previous_preferences(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from xllama_remote.api.config import set_interactive_tools

    old = b'[agent]\ninteractive_tools = "read"\n'
    isolated_config.write_bytes(old)

    def disk_full(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", disk_full)
    with pytest.raises(ConfigError, match="disk full"):
        set_interactive_tools("auto", config_path=isolated_config)
    assert isolated_config.read_bytes() == old


@pytest.mark.skipif(not POSIX_MODES, reason="permission bits are not enforced here")
def test_a_config_edit_keeps_the_file_permissions(isolated_config: Path) -> None:
    import stat

    from xllama_remote.api.config import trust_dir

    isolated_config.write_text('base_url = "http://console:11434/v1"\n', encoding="utf-8")
    isolated_config.chmod(0o644)
    trust_dir(isolated_config.parent / "work", config_path=isolated_config)
    assert stat.S_IMODE(isolated_config.stat().st_mode) == 0o644
    fresh = isolated_config.parent / "new" / "config.toml"
    trust_dir(isolated_config.parent / "work", config_path=fresh)
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o600


@pytest.mark.parametrize("raw", ["-1", '"x"', "4000", "0.5", "true"])
def test_daemon_queue_wait_out_of_range_is_a_config_error(isolated_config: Path, raw: str) -> None:
    isolated_config.write_text(
        f'base_url = "{FILE_URL}"\n[daemon]\nqueue_wait_s = {raw}\n', encoding="utf-8"
    )
    result = CliRunner().invoke(app, ["daemon", "start"])
    assert result.exit_code == 2
    assert "[daemon] queue_wait_s must be 0 (no queue) or 1–3600 s" in cli_output(result)


@pytest.mark.parametrize(("raw", "seconds"), [("0", 0.0), ("300", 300.0), ("3600", 3600.0)])
def test_daemon_queue_wait_accepts_zero_and_up_to_an_hour(
    isolated_config: Path, raw: str, seconds: float
) -> None:
    from xllama_remote.cli.daemon import _queue_wait

    isolated_config.write_text(f"[daemon]\nqueue_wait_s = {raw}\n", encoding="utf-8")
    assert _queue_wait() == seconds


def test_daemon_queue_wait_defaults_to_300(isolated_config: Path) -> None:
    from xllama_remote.cli.daemon import _queue_wait

    assert _queue_wait() == 300.0

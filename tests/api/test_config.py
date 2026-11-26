"""Config values outside the base URL: the reply timeout."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_timeout_from_env_profile_or_file(tmp_path: Path) -> None:
    from xllama_remote.api.config import DEFAULT_TIMEOUT_S, resolve

    path = tmp_path / "config.toml"
    path.write_text(
        'timeout_s = 900\n[profiles.x]\nbase_url = "http://h.invalid/v1"\ntimeout_s = 1200\n'
    )
    assert resolve(cli_base_url="http://h.invalid", config_path=path, environ={}).timeout_s == 900
    assert resolve(cli_profile="x", config_path=path, environ={}).timeout_s == 1200
    env = {"XLR_TIMEOUT": "60"}
    assert resolve(cli_profile="x", config_path=path, environ=env).timeout_s == 60
    path.write_text('base_url = "http://h.invalid/v1"\n')
    assert resolve(config_path=path, environ={}).timeout_s == DEFAULT_TIMEOUT_S


@pytest.mark.parametrize("bad", ["0", "-5", "soon", "inf"])
def test_bad_timeout_is_a_config_error(tmp_path: Path, bad: str) -> None:
    from xllama_remote.api.config import resolve
    from xllama_remote.api.errors import ConfigError

    path = tmp_path / "config.toml"
    path.write_text('base_url = "http://h.invalid/v1"\n')
    with pytest.raises(ConfigError, match="timeout_s"):
        resolve(config_path=path, environ={"XLR_TIMEOUT": bad})


@pytest.mark.parametrize("value", ["0", "false", "-1"])
def test_a_falsy_or_negative_timeout_in_the_file_is_an_error(tmp_path: Path, value: str) -> None:
    from xllama_remote.api.config import resolve
    from xllama_remote.api.errors import ConfigError

    path = tmp_path / "config.toml"
    path.write_text(
        f'timeout_s = 50\n[profiles.x]\nbase_url = "http://h.invalid/v1"\ntimeout_s = {value}\n'
    )
    with pytest.raises(ConfigError, match="timeout_s"):
        resolve(cli_profile="x", config_path=path, environ={})

"""Resolve the xllama LAN API base URL without baking in a console address."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from platformdirs import user_config_dir

from xllama_remote.errors import ConfigError

APP_NAME = "xlr"
APP_AUTHOR = "gianlucamazza"
ENV_BASE_URL = "XLR_BASE_URL"
Source = Literal["flag", "env", "file"]

MISSING_BASE_URL = (
    "No LAN API base URL is set. Pass --base-url, set the XLR_BASE_URL "
    "environment variable, or save one with: "
    "xlr config --set http://<console-ip>:11434/v1"
)


@dataclass(frozen=True)
class ResolvedConfig:
    """A resolved OpenAI-compatible base URL and where it came from."""

    base_url: str
    source: Source
    config_path: Path


def config_file_path() -> Path:
    """Return the user config file path (`config.toml` under the platform config dir)."""
    return Path(user_config_dir(APP_NAME, APP_AUTHOR)) / "config.toml"


def normalize_base_url(url: str) -> str:
    """Validate a base URL and append `/v1` when the caller only gave host and port."""
    stripped = url.strip()
    if not stripped:
        raise ConfigError("Base URL is empty.")
    parsed = urlparse(stripped)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError("Base URL must be an http(s) URL such as http://<console-ip>:11434/v1")
    path = parsed.path.rstrip("/")
    if path == "":
        path = "/v1"
    normalized = f"{parsed.scheme}://{parsed.netloc}{path}"
    if parsed.query:
        normalized = f"{normalized}?{parsed.query}"
    return normalized


def _read_file_base_url(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Could not read config file {path}: {exc}") from exc
    raw = data.get("base_url")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return normalize_base_url(raw)


def resolve_base_url(
    cli_base_url: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    config_path: Path | None = None,
) -> ResolvedConfig:
    """Resolve the base URL: CLI flag, then `XLR_BASE_URL`, then the config file."""
    path = config_path if config_path is not None else config_file_path()
    env = environ if environ is not None else os.environ

    if cli_base_url and cli_base_url.strip():
        return ResolvedConfig(normalize_base_url(cli_base_url), "flag", path)

    env_value = env.get(ENV_BASE_URL)
    if env_value and env_value.strip():
        return ResolvedConfig(normalize_base_url(env_value), "env", path)

    file_value = _read_file_base_url(path)
    if file_value:
        return ResolvedConfig(file_value, "file", path)

    raise ConfigError(MISSING_BASE_URL)


def write_base_url(url: str, *, config_path: Path | None = None) -> Path:
    """Persist a normalized base URL to the user config file."""
    normalized = normalize_base_url(url)
    path = config_path if config_path is not None else config_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    escaped = normalized.replace("\\", "\\\\").replace('"', '\\"')
    path.write_text(f'base_url = "{escaped}"\n', encoding="utf-8")
    return path

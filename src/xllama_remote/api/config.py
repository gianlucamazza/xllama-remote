# SPDX-License-Identifier: MIT
"""Resolve the xllama LAN API base URL without baking in a console address.

Precedence: ``--base-url`` > ``XLR_BASE_URL`` > profile (``--profile`` >
``XLR_PROFILE`` > ``default_profile``) > top-level ``base_url`` in the file.

File format (``config.toml`` in the platform config dir)::

    default_profile = "living-room"
    base_url = "http://<console-ip>:11434/v1"   # legacy / fallback
    model = "lfm25-8b-a1b"                      # default model for that fallback

    [profiles.living-room]
    base_url = "http://<console-ip>:11434/v1"
    model = "lfm25-1.2b-instruct"               # optional default model

    [profiles.cloud]                            # any OpenAI-compatible endpoint
    base_url = "https://openrouter.ai/api/v1"
    backend = "openai"
    api_key_env = "OPENROUTER_API_KEY"          # the key itself never goes in this file
    model = "meta-llama/llama-3.1-8b-instruct"

    [models."meta-llama/llama-3.1-8b-instruct"] # optional per-model overrides
    n_ctx = 16384
    max_tools = 6

    [agent]                                     # optional harness settings
    allow_shell = ["git status*", "ls*"]
    sandbox = "auto"                            # run_shell in bubblewrap: auto | bwrap | off
    sandbox_read = ["~/.local/share/uv"]        # extra read-only paths inside it
    deny = ["rm -rf*"]

    [mcp.servers.time]                          # MCP tools (pip extra [mcp]), off by default
    command = ["uvx", "mcp-server-time"]
    enabled = true
    allow = ["get_current_time"]

    [[hooks]]
    event = "pre_tool"                          # or "post_tool"
    command = "my-audit-script"
"""

from __future__ import annotations

import math
import os
import stat
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal
from urllib.parse import urlparse

import tomli_w
from filelock import FileLock, Timeout
from platformdirs import user_config_dir

from xllama_remote.api.errors import ConfigError

APP_NAME = "xlr"
APP_AUTHOR = "gianlucamazza"
ENV_BASE_URL = "XLR_BASE_URL"
ENV_PROFILE = "XLR_PROFILE"
ENV_BACKEND = "XLR_BACKEND"
ENV_MODEL = "XLR_MODEL"
ENV_LANG = "XLR_LANG"
ENV_API_KEY = "XLR_API_KEY"
ENV_TIMEOUT = "XLR_TIMEOUT"
DEFAULT_TIMEOUT_S = 300.0  # longest silence between two chunks of a reply
BACKENDS = ("auto", "xllama", "openai")
Source = Literal["flag", "env", "profile", "file"]

MISSING_BASE_URL = (
    "No LAN API base URL is set. Pass --base-url, set the XLR_BASE_URL "
    "environment variable, or save one with: "
    "xlr config set http://<console-ip>:11434/v1 (or find it: xlr discover --save)"
)


@dataclass(frozen=True)
class ResolvedConfig:
    """A resolved OpenAI-compatible base URL and where it came from."""

    base_url: str
    source: Source
    config_path: Path
    profile: str | None = None
    model: str | None = None
    backend: str = "auto"  # "auto" | "xllama" | "openai"
    language: str | None = None  # reply language (ISO 639-1); None = the model mirrors
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = DEFAULT_TIMEOUT_S


def config_file_path() -> Path:
    """Return the user config file path (``config.toml`` under the platform config dir)."""
    return Path(user_config_dir(APP_NAME, APP_AUTHOR)) / "config.toml"


def normalize_base_url(url: str) -> str:
    """Validate a base URL and append ``/v1`` when only host and port were given."""
    stripped = url.strip()
    if not stripped:
        raise ConfigError("Base URL is empty.")
    parsed = urlparse(stripped)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError("Base URL must be an http(s) URL such as http://<console-ip>:11434/v1")
    path = parsed.path.rstrip("/") or "/v1"
    normalized = f"{parsed.scheme}://{parsed.netloc}{path}"
    if parsed.query:
        normalized = f"{normalized}?{parsed.query}"
    return normalized


def load_file(path: Path | None = None) -> dict[str, Any]:
    """Read the config file; a missing file is an empty config."""
    path = path if path is not None else config_file_path()
    if not path.is_file():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Could not read config file {path}: {exc}") from exc


@contextmanager
def _edit_file(path: Path | None, *, replace: bool = False) -> Iterator[dict[str, Any]]:
    """Serialize read/modify/write and publish a complete TOML file to lock-free readers.

    The new file keeps the old one's permission bits; a file created here is
    private to the user (0600), like the temporary file it starts as."""
    target = (path if path is not None else config_file_path()).resolve()
    temp: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(
            target.with_suffix(target.suffix + ".lock"), timeout=2, preserve_lock_file=True
        ):
            data = {} if replace else load_file(target)
            yield data
            with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temp = Path(stream.name)
                tomli_w.dump(data, stream)
                stream.flush()
                os.fsync(stream.fileno())
            if target.exists():
                os.chmod(temp, stat.S_IMODE(target.stat().st_mode))
            os.replace(temp, target)
    except Timeout as exc:
        raise ConfigError("Configuration is busy. Try again.") from exc
    except OSError as exc:
        raise ConfigError(f"Cannot write configuration {target}: {exc}") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def save_file(data: Mapping[str, Any], path: Path | None = None) -> Path:
    path = path if path is not None else config_file_path()
    with _edit_file(path, replace=True) as target:
        target.update(data)
    return path


def _profiles(data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw = data.get("profiles")
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(v, dict)}


def _timeout(raw: object) -> float:
    """``timeout_s`` / ``XLR_TIMEOUT``: seconds a reply may stay silent (default 300)."""
    if raw is None or raw == "":
        return DEFAULT_TIMEOUT_S
    value = float("nan")
    if isinstance(raw, (int, float, str)) and not isinstance(raw, bool):
        try:
            value = float(raw)
        except ValueError:
            pass
    if not (math.isfinite(value) and value > 0):
        raise ConfigError(
            f"timeout_s / {ENV_TIMEOUT} must be a number of seconds > 0, not {raw!r}."
        )
    return value


def resolve(
    cli_base_url: str | None = None,
    cli_profile: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    config_path: Path | None = None,
) -> ResolvedConfig:
    """Resolve base URL, active profile and its default model."""
    path = config_path if config_path is not None else config_file_path()
    env = environ if environ is not None else os.environ
    data = load_file(path)
    profiles = _profiles(data)

    profile_name = (
        (cli_profile or "").strip()
        or env.get(ENV_PROFILE, "").strip()
        or str(data.get("default_profile") or "").strip()
        or None
    )
    profile: dict[str, Any] = {}
    if profile_name:
        if profile_name not in profiles:
            known = ", ".join(sorted(profiles)) or "none"
            raise ConfigError(f"Unknown profile {profile_name!r} (known: {known}).")
        profile = profiles[profile_name]
    # The default model belongs to the table that holds the URL it is used
    # with: the profile's, else the top-level one.
    saved = profile.get("model") if profile_name else data.get("model")
    model = env.get(ENV_MODEL) or (saved if isinstance(saved, str) and saved else None)
    backend = str(env.get(ENV_BACKEND) or profile.get("backend") or data.get("backend") or "auto")
    if backend not in BACKENDS:
        raise ConfigError(f"backend must be one of {', '.join(BACKENDS)} (got {backend!r}).")
    key_env = profile.get("api_key_env") or data.get("api_key_env")
    api_key = env.get(ENV_API_KEY) or (env.get(str(key_env)) if key_env else None) or None

    language = env.get(ENV_LANG) or profile.get("language") or data.get("language") or None
    # The first value that is set, not the first truthy one: timeout_s = 0 is an error.
    timeouts = (env.get(ENV_TIMEOUT), profile.get("timeout_s"), data.get("timeout_s"))
    timeout_s = _timeout(next((v for v in timeouts if v is not None and v != ""), None))

    def done(url: str, source: Source) -> ResolvedConfig:
        # A profile's default model belongs to that profile's server: when the
        # URL comes from --base-url or XLR_BASE_URL, only XLR_MODEL applies.
        chosen = model if source in ("profile", "file") else env.get(ENV_MODEL)
        return ResolvedConfig(
            normalize_base_url(url),
            source,
            path,
            profile_name,
            chosen,
            backend,
            str(language) if language else None,
            api_key,
            timeout_s,
        )

    if cli_base_url and cli_base_url.strip():
        return done(cli_base_url, "flag")
    env_value = env.get(ENV_BASE_URL, "")
    if env_value.strip():
        return done(env_value, "env")
    prof_url = profile.get("base_url")
    if isinstance(prof_url, str) and prof_url.strip():
        return done(prof_url, "profile")
    file_url = data.get("base_url")
    if isinstance(file_url, str) and file_url.strip():
        return done(file_url, "file")
    raise ConfigError(MISSING_BASE_URL)


def resolve_base_url(
    cli_base_url: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    config_path: Path | None = None,
) -> ResolvedConfig:
    """Back-compatible wrapper: resolve without an explicit profile."""
    return resolve(cli_base_url, None, environ=environ, config_path=config_path)


def write_base_url(url: str, *, config_path: Path | None = None) -> Path:
    """Persist a normalized top-level base URL, keeping every other key."""
    path = config_path if config_path is not None else config_file_path()
    with _edit_file(path) as data:
        data["base_url"] = normalize_base_url(url)
    return path


def save_profile(
    name: str,
    base_url: str,
    *,
    model: str | None = None,
    make_default: bool = False,
    backend: str | None = None,
    api_key_env: str | None = None,
    config_path: Path | None = None,
) -> Path:
    """Create or replace ``[profiles.<name>]``."""
    if not name.strip():
        raise ConfigError("Profile name is empty.")
    path = config_path if config_path is not None else config_file_path()
    with _edit_file(path) as data:
        profiles = _profiles(data)
        entry: dict[str, Any] = {"base_url": normalize_base_url(base_url)}
        if model:
            entry["model"] = model
        if backend:
            if backend not in BACKENDS:
                raise ConfigError(f"backend must be one of {', '.join(BACKENDS)}.")
            entry["backend"] = backend
        if api_key_env:
            entry["api_key_env"] = api_key_env
        profiles[name] = entry
        data["profiles"] = profiles
        if make_default:
            data["default_profile"] = name
    return path


def saved_default_model(profile: str | None, *, config_path: Path | None = None) -> str | None:
    """The default model written in the file for ``profile`` (else top level),
    whatever ``XLR_MODEL`` says."""
    data = load_file(config_path)
    table = _profiles(data).get(profile, {}) if profile else data
    saved = table.get("model")
    return saved if isinstance(saved, str) and saved else None


def save_default_model(
    model: str | None, *, profile: str | None, config_path: Path | None = None
) -> Path:
    """Set (or, with None, clear) the default model: ``[profiles.<profile>] model``,
    else the top-level ``model`` used with the top-level ``base_url``."""
    path = config_path if config_path is not None else config_file_path()
    with _edit_file(path) as data:
        target: dict[str, Any] = data
        if profile:
            found = _profiles(data)
            if profile not in found:
                known = ", ".join(sorted(found)) or "none"
                raise ConfigError(f"Unknown profile {profile!r} (known: {known}).")
            target = found[profile]
            data["profiles"] = found
        if model:
            target["model"] = model
        else:
            target.pop("model", None)
    return path


def table(name: str, *, config_path: Path | None = None) -> dict[str, Any] | None:
    """A top-level table such as ``[web]``, or None when the file has no such table."""
    raw = load_file(config_path).get(name)
    return raw if isinstance(raw, dict) else None


def section(name: str, *, config_path: Path | None = None) -> dict[str, Any]:
    """Return a top-level table such as ``[agent]`` (empty when absent)."""
    return table(name, config_path=config_path) or {}


def hooks(*, config_path: Path | None = None) -> list[dict[str, Any]]:
    raw = load_file(config_path).get("hooks")
    return [h for h in raw if isinstance(h, dict)] if isinstance(raw, list) else []


def profiles(*, config_path: Path | None = None) -> dict[str, dict[str, Any]]:
    return _profiles(load_file(config_path))


def use_profile(name: str, *, config_path: Path | None = None) -> Path:
    """Make ``name`` the default profile."""
    path = config_path if config_path is not None else config_file_path()
    with _edit_file(path) as data:
        if name not in _profiles(data):
            known = ", ".join(sorted(_profiles(data))) or "none"
            raise ConfigError(f"Unknown profile {name!r} (known: {known}).")
        data["default_profile"] = name
    return path


def remove_profile(name: str, *, config_path: Path | None = None) -> Path:
    path = config_path if config_path is not None else config_file_path()
    with _edit_file(path) as data:
        found = _profiles(data)
        if name not in found:
            raise ConfigError(f"Unknown profile {name!r}.")
        del found[name]
        data["profiles"] = found
        if data.get("default_profile") == name:
            data.pop("default_profile")
    return path


def model_overrides(model_id: str | None, *, config_path: Path | None = None) -> dict[str, Any]:
    """``[models."<id>"]`` table for one model (empty when absent)."""
    raw = load_file(config_path).get("models")
    if not isinstance(raw, dict) or not model_id:
        return {}
    entry = raw.get(model_id)
    return entry if isinstance(entry, dict) else {}


def trusted_dirs(*, config_path: Path | None = None) -> list[Path]:
    """Folders where the user allowed tools (``[trust] dirs``)."""
    raw = section("trust", config_path=config_path).get("dirs")
    return (
        [Path(d).expanduser() for d in raw if isinstance(d, str)] if isinstance(raw, list) else []
    )


def trust_dir(path: Path, *, config_path: Path | None = None) -> Path:
    target = config_path if config_path is not None else config_file_path()
    with _edit_file(target) as data:
        raw = data.get("trust")
        trust: dict[str, Any] = raw if isinstance(raw, dict) else {}
        dirs = [d for d in trust.get("dirs", []) if isinstance(d, str)]
        if str(path) not in dirs:
            dirs.append(str(path))
        trust["dirs"] = dirs
        data["trust"] = trust
    return target


def set_interactive_tools(profile: str, *, config_path: Path | None = None) -> None:
    """Persist the CLI-validated default without replacing other agent preferences."""
    with _edit_file(config_path) as data:
        agent = data.setdefault("agent", {})
        if not isinstance(agent, dict):
            raise ConfigError("[agent] must be a table.")
        agent["interactive_tools"] = profile

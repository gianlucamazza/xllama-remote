# SPDX-License-Identifier: MIT
"""``[web]`` in config.toml.

::

    [web]
    search = "searxng"                     # or "brave"; omit for web_fetch only
    searxng_url = "http://<searxng-host>:8888"
    # brave_api_key_env = "BRAVE_API_KEY"  # the key stays in the environment
    allow_search = false                   # true: searches run without asking
    allow_domains = ["docs.python.org", "*.wikipedia.org"]  # fetched without asking
    max_bytes = 2000000
    in_profiles = true                     # false: only -t web / all offer the web tools

With a ``[web]`` table (even an empty one) the web tools join the read, edit and shell
profiles (see ``tools.get_tools``); without one they stay on request.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from xllama_remote.api.errors import ConfigError
from xllama_remote.harness.web.fetch import MAX_BYTES
from xllama_remote.harness.web.search import Brave, SearchProvider, Searxng

PROVIDERS = ("searxng", "brave")


@dataclass(frozen=True)
class WebSettings:
    provider: SearchProvider | None = None
    allow_search: bool = False
    allow_domains: tuple[str, ...] = ()
    max_bytes: int = MAX_BYTES
    in_profiles: bool = False  # web tools join read/edit/shell


def parse(section: dict[str, Any] | None) -> WebSettings:
    """``section`` is the ``[web]`` table, None when the config has none."""
    present = section is not None
    section = section or {}
    where = "[web]"
    search = section.get("search")
    provider: SearchProvider | None = None
    if search == "searxng":
        url = section.get("searxng_url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ConfigError(f'{where} search = "searxng" needs searxng_url = "http(s)://..."')
        provider = Searxng(url)
    elif search == "brave":
        env = section.get("brave_api_key_env", "BRAVE_API_KEY")
        if not isinstance(env, str) or not env:
            raise ConfigError(f"{where} brave_api_key_env is an environment variable name.")
        provider = Brave(env)
    elif search is not None:
        raise ConfigError(f"{where} search must be one of {', '.join(PROVIDERS)}, not {search!r}.")
    allow_search = section.get("allow_search", False)
    if not isinstance(allow_search, bool):
        raise ConfigError(f"{where} allow_search must be true or false.")
    domains = section.get("allow_domains", [])
    if not isinstance(domains, list) or not all(isinstance(d, str) and d for d in domains):
        raise ConfigError(f"{where} allow_domains must be a list of host names or patterns.")
    max_bytes = section.get("max_bytes", MAX_BYTES)
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ConfigError(f"{where} max_bytes must be a positive integer.")
    in_profiles = section.get("in_profiles", True)
    if not isinstance(in_profiles, bool):
        raise ConfigError(f"{where} in_profiles must be true or false.")
    return WebSettings(
        provider,
        allow_search,
        tuple(d.lower() for d in domains),
        max_bytes,
        in_profiles=present and in_profiles,
    )

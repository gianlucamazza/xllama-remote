# SPDX-License-Identifier: MIT
"""Search providers for ``web_search``: official APIs, never scraped result pages.

* SearXNG: a metasearch engine you host (no key, queries stay yours). Its
  JSON API must be enabled (``search.formats: [html, json]`` in
  ``settings.yml``).
* Brave Search API: an independent index; the key comes from an
  environment variable, never from the config file.

The provider URL is configuration, not something the model chooses, so a
SearXNG instance on the local network is fine (unlike ``web_fetch``).
"""

from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from xllama_remote.api import network
from xllama_remote.harness.context import TOOL_OUTPUT_LIMIT
from xllama_remote.harness.tools import ToolError
from xllama_remote.harness.web.fetch import USER_AGENT

RESULTS = 5
SNIPPET_CHARS = 200
TIMEOUT_S = 15.0
BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
TAG = re.compile(r"<[^>]+>")


class ProviderError(ToolError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Result:
    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    @property
    def name(self) -> str: ...

    def search(self, query: str, n: int = RESULTS, language: str | None = None) -> list[Result]:
        """``language`` is the session's reply language (an ISO code), or None."""
        ...


def _clean(text: object) -> str:
    return " ".join(html.unescape(TAG.sub("", str(text or ""))).split())


def _get(url: str, *, params: dict[str, Any], headers: dict[str, str], who: str) -> Any:
    try:
        response = httpx.get(
            url,
            params=params,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json", **headers},
            timeout=TIMEOUT_S,
            # A self-hosted engine on the LAN never through a proxy (#70).
            **network.options(url),
        )
    except httpx.HTTPError as exc:
        raise ProviderError(f"{who} is not reachable: {exc}") from exc
    if response.status_code >= 400:
        raise ProviderError(f"{who} answered HTTP {response.status_code}", response.status_code)
    try:
        return response.json()
    except ValueError as exc:
        raise ProviderError(f"{who} did not answer with JSON") from exc


@dataclass(frozen=True)
class Searxng:
    url: str
    name: str = "searxng"

    def search(self, query: str, n: int = RESULTS, language: str | None = None) -> list[Result]:
        # The reply language picks the engines' language, so "ultime notizie"
        # also finds Italian sources; without one the instance's default holds.
        params = {"q": query, "format": "json", **({"language": language} if language else {})}
        try:
            body = _get(
                f"{self.url.rstrip('/')}/search",
                params=params,
                headers={},
                who="SearXNG",
            )
        except ProviderError as exc:
            if exc.status == 403:
                raise ToolError(
                    "SearXNG refused the JSON API: add json to search.formats in settings.yml"
                ) from exc
            raise
        rows = body.get("results") if isinstance(body, dict) else None
        return [
            Result(_clean(r.get("title")), str(r.get("url")), _clean(r.get("content")))
            for r in (rows or [])
            if isinstance(r, dict) and r.get("url")
        ][:n]


@dataclass(frozen=True)
class Brave:
    api_key_env: str = "BRAVE_API_KEY"
    name: str = "brave"

    def search(self, query: str, n: int = RESULTS, language: str | None = None) -> list[Result]:
        del language  # not sent: Brave's search_lang has its own code list
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ToolError(f"{self.api_key_env} is not set (Brave Search API key)")
        body = _get(
            BRAVE_URL,
            params={"q": query, "count": n},
            headers={"X-Subscription-Token": key},
            who="Brave Search",
        )
        web = body.get("web") if isinstance(body, dict) else None
        rows = web.get("results") if isinstance(web, dict) else None
        return [
            Result(_clean(r.get("title")), str(r.get("url")), _clean(r.get("description")))
            for r in (rows or [])
            if isinstance(r, dict) and r.get("url")
        ][:n]


def render(query: str, results: list[Result], limit: int = TOOL_OUTPUT_LIMIT) -> str:
    if not results:
        return f"no results for {query!r}"
    per = max(80, min(SNIPPET_CHARS, (limit - 60) // len(results) - 120))
    lines = [f"results for {query[:80]!r} (web_fetch a URL to read it):"]
    for i, r in enumerate(results, 1):
        snippet = r.snippet if len(r.snippet) <= per else r.snippet[:per].rsplit(" ", 1)[0] + "…"
        lines.append(f"{i}. {r.title[:120]}\n   {r.url}\n   {snippet}")
    return "\n".join(lines)

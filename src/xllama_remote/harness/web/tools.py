# SPDX-License-Identifier: MIT
"""The ``web_search`` and ``web_fetch`` tools (risk ``web``)."""

from __future__ import annotations

from typing import Any

from xllama_remote.harness.tools.registry import Tool, ToolContext, ToolError
from xllama_remote.harness.web import Web, extract, passages, search
from xllama_remote.harness.web.fetch import FetchError


def _web(ctx: ToolContext) -> Web:
    if ctx.web is None:
        raise ToolError("web tools are not available in this session")
    return ctx.web


def web_search(args: dict[str, Any], ctx: ToolContext) -> str:
    web = _web(ctx)
    if web.provider is None:
        raise ToolError('no search provider: set [web] search = "searxng" or "brave"')
    query = str(args["query"]).strip()
    if not query:
        raise ToolError("query is empty")
    return search.render(query, web.provider.search(query, language=web.language))


def web_fetch(args: dict[str, Any], ctx: ToolContext) -> str:
    web = _web(ctx)
    url = str(args["url"]).strip()

    # Typed by the user: fetched as asked. Found by the model: robots.txt applies.
    def redirect(source: str, target: str) -> None:
        decision = ctx.permissions.check_redirect("web_fetch", source, target)
        if not decision.allowed:
            raise FetchError(f"not following the redirect to {target}: {decision.reason}")

    page = web.fetcher.get(url, robots=web.urls.source(url) != "user", on_redirect=redirect)
    doc = extract.document(page)
    query = str(args.get("query") or "").strip() or f"{doc.title} {web.task}"
    title = doc.title + (" (page cut at the size limit)" if page.truncated else "")
    return passages.render(passages.split(doc.text), url=page.url, title=title, query=query)


def _schema(required: list[str], **props: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
        "required": required,
        "additionalProperties": False,  # as the built-in tools' (tools/builtin._obj)
    }


ALL: list[Tool] = [
    Tool(
        "web_search",
        "Search the web. Returns titles, URLs and snippets; use web_fetch to read a result.",
        _schema(["query"], query="search terms, e.g. python 3.13 release date"),
        "web",
        web_search,
        lambda a: f"web_search: {a.get('query')}",
    ),
    Tool(
        "web_fetch",
        "Read a web page by its URL and return the parts that match the query.",
        _schema(
            ["url"],
            url="the full URL, e.g. https://docs.python.org/3/",
            query="what to look for on the page",
        ),
        "web",
        web_fetch,
        lambda a: f"web_fetch: {a.get('url')}",
    ),
]

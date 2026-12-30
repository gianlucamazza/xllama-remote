# SPDX-License-Identifier: MIT
"""Web tools: ``web_search`` and ``web_fetch``, run on this machine.

See :mod:`.fetch` (what a fetch can reach), :mod:`.provenance` (which URLs
run without asking), :mod:`.passages` (what the model gets back) and
:mod:`.search` (providers). Browsers and JavaScript-heavy pages are left to
an MCP server such as Playwright's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from xllama_remote.harness.tools.registry import WEB_TOOLS
from xllama_remote.harness.web.fetch import Fetcher
from xllama_remote.harness.web.provenance import UrlLedger
from xllama_remote.harness.web.search import SearchProvider


@dataclass
class Web:
    """What the web tools share for one session."""

    fetcher: Fetcher = field(default_factory=Fetcher)
    provider: SearchProvider | None = None
    urls: UrlLedger = field(default_factory=UrlLedger)
    task: str = ""  # the latest user message: the default query for web_fetch
    language: str | None = None  # the turn's reply language: web_search asks for it

    def begin(self, task: str, history: list[dict[str, Any]], language: str | None = None) -> None:
        """A new user turn: every user message so far is a source of typed URLs."""
        from xllama_remote.harness.compaction import SUMMARY_PREFIX

        calls: dict[str, str] = {}  # tool_call_id → tool name
        for message in history:
            for call in message.get("tool_calls") or []:
                calls[str(call.get("id"))] = str(call.get("function", {}).get("name"))
            content, role = message.get("content"), message.get("role")
            if not isinstance(content, str):
                continue
            # The model's own words never vouch for a URL, nor does a /compact
            # summary (model-written), nor a non-web tool result (it echoes the
            # model's arguments). Results of web_search/web_fetch do.
            if role == "user" and not content.startswith(SUMMARY_PREFIX):
                self.urls.note(content, "user")
            elif role == "tool" and calls.get(str(message.get("tool_call_id"))) in WEB_TOOLS:
                self.urls.note(content, "tool")
        self.urls.note(task, "user")
        self.task = task
        self.language = language

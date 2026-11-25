# SPDX-License-Identifier: MIT
"""Readable text of a fetched page: main content as markdown, boilerplate dropped.

HTML goes through trafilatura (Apache-2.0, optional ``[web]`` extra), the
extractor that leads the main-content benchmarks; menus, footers and cookie
banners would otherwise fill a small model's context. Text, markdown and
JSON are used as they are.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Any

from xllama_remote.harness.tools import ToolError
from xllama_remote.harness.web.fetch import HTML_TYPES, Page

# Footnote markers ("<sup>[[18]](…#cite_note-…)</sup>") cost tokens and say nothing.
FOOTNOTE = re.compile(r"<sup>.*?</sup>|\[\\\[[^\]]*\\\]\]\((?:<[^>]*>|[^)\s]*)\)", re.DOTALL)
ANGLE_LINK = re.compile(r"\]\(<([^>\s]+)>\)")
INSTALL_HINT = "web_fetch needs the optional HTML extractor: uv tool install 'xllama-remote[web]'"


@dataclass(frozen=True)
class Document:
    title: str
    text: str


def _trafilatura() -> Any:
    try:
        with warnings.catch_warnings():  # urllib3 warns about SOCKS at import
            warnings.simplefilter("ignore")
            import trafilatura
    except ImportError as exc:
        raise ToolError(INSTALL_HINT) from exc
    return trafilatura


def available() -> bool:
    try:
        _trafilatura()
    except ToolError:
        return False
    return True


def document(page: Page) -> Document:
    if page.content_type not in HTML_TYPES:
        return Document("", page.text.strip())
    trafilatura = _trafilatura()
    options = {"url": page.url, "include_links": True, "include_tables": True}
    text = trafilatura.extract(page.text, output_format="markdown", **options)
    if not text:  # short or unusual pages: trade precision for recall once
        text = trafilatura.extract(
            page.text, output_format="markdown", favor_recall=True, **options
        )
    if not text:
        raise ToolError(f"no readable text on {page.url} (it may need JavaScript)")
    text = ANGLE_LINK.sub(r"](\1)", FOOTNOTE.sub("", text))
    meta = trafilatura.extract_metadata(page.text, default_url=page.url)
    title = (getattr(meta, "title", None) or "").strip()
    return Document(title, text.strip())

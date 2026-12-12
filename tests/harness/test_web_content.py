# SPDX-License-Identifier: MIT
"""Page text → passages, search providers, URL provenance, [web] settings, BM25."""

from __future__ import annotations

import re
from typing import Any

import httpx
import pytest
import respx

from xllama_remote.api.errors import ConfigError
from xllama_remote.harness import bm25
from xllama_remote.harness.compaction import SUMMARY_PREFIX
from xllama_remote.harness.context import TOOL_OUTPUT_LIMIT
from xllama_remote.harness.tools import ToolError
from xllama_remote.harness.web import Web, extract, passages, search, settings
from xllama_remote.harness.web.fetch import Page
from xllama_remote.harness.web.provenance import UrlLedger, find, normalize


def test_bm25_rank_is_stable_and_unicode() -> None:
    docs = ["read a file", "città e perché", "write a file", "nothing"]
    assert bm25.rank(docs, "città")[0] == 1
    assert bm25.rank(docs, "zzz") == [0, 1, 2, 3]  # ties keep the given order
    assert bm25.rank(docs, "write file")[0] == 2


def test_split_merges_short_and_cuts_long_paragraphs() -> None:
    text = "# Title\n\nshort one.\n\nshort two.\n\n" + "A long sentence here. " * 60
    parts = passages.split(text, size=400)
    assert parts[0].startswith("# Title") and "short two." in parts[0]
    assert all(len(p) <= 400 for p in parts) and len(parts) > 3
    assert all(p.endswith(".") for p in parts[1:-1])  # cut at sentence ends


def test_render_picks_matching_passages_in_page_order_within_the_limit() -> None:
    parts = [f"filler paragraph number {i} about nothing in particular. " * 3 for i in range(40)]
    parts[30] = "The release date of version 3.13 was October 2024."
    parts[5] = "Version 3.13 adds a free-threaded build."
    out = passages.render(parts, url="https://x.org/a", title="Notes", query="3.13 release date")
    assert len(out) <= TOOL_OUTPUT_LIMIT
    assert out.index("free-threaded") < out.index("October 2024")  # page order
    assert out.startswith("Notes\nhttps://x.org/a\n" + passages.UNTRUSTED)
    assert f"of {len(parts)} for '3.13 release date'" in out
    top = passages.render(parts, url="u", title="", query="")
    assert "number 0 " in top and "October" not in top  # no query: from the top


def test_extract_html_and_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("trafilatura")
    body = (
        "<html><head><title>Guide</title></head><body><nav>Home | About</nav><article>"
        + "<h1>Install</h1>"
        + "".join(f"<p>Step {i}: run the installer and follow the prompts.</p>" for i in range(8))
        + "</article><footer>© 2026</footer></body></html>"
    )
    doc = extract.document(Page("https://x.org/g", "text/html", body, False))
    assert "Step 3" in doc.text and "© 2026" not in doc.text
    plain = extract.document(Page("https://x.org/t", "text/plain", "  raw <b>text</b> ", False))
    assert plain == extract.Document("", "raw <b>text</b>")
    noted = extract.FOOTNOTE.sub("", r"began.<sup>[\[18\]](<https://w/P_(x)#c-1>)</sup> ok")
    assert noted == "began. ok"


def test_extract_without_the_extra_is_a_clear_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real = builtins.__import__

    def no_trafilatura(name: str, *a: Any, **k: Any) -> Any:
        if name == "trafilatura":
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_trafilatura)
    with pytest.raises(ToolError, match=r"\[web\]"):
        extract.document(Page("https://x.org", "text/html", "<p>x</p>", False))
    assert extract.available() is False


@respx.mock
def test_searxng_and_brave(monkeypatch: pytest.MonkeyPatch) -> None:
    respx.get("http://searx.lan:8888/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"title": "Python <b>3.13</b>", "url": "https://python.org/", "content": "New"},
                    {"title": "no url"},
                ]
            },
        )
    )
    found = search.Searxng("http://searx.lan:8888/").search("python")
    assert found == [search.Result("Python 3.13", "https://python.org/", "New")]
    assert respx.calls.last.request.url.params["format"] == "json"
    assert "language" not in respx.calls.last.request.url.params  # the instance's default
    search.Searxng("http://searx.lan:8888/").search("notizie", language="it")
    assert respx.calls.last.request.url.params["language"] == "it"
    respx.get("http://searx.off/search").mock(return_value=httpx.Response(403))
    with pytest.raises(ToolError, match=re.escape("search.formats")):
        search.Searxng("http://searx.off").search("x")

    brave = search.Brave("XLR_TEST_BRAVE")
    monkeypatch.delenv("XLR_TEST_BRAVE", raising=False)
    with pytest.raises(ToolError, match="XLR_TEST_BRAVE is not set"):
        brave.search("x")
    monkeypatch.setenv("XLR_TEST_BRAVE", "k")
    route = respx.get(search.BRAVE_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {"title": "T", "url": "https://t.org", "description": "<strong>d</strong>"}
                    ]
                }
            },
        )
    )
    assert brave.search("x") == [search.Result("T", "https://t.org", "d")]
    assert route.calls.last.request.headers["x-subscription-token"] == "k"


def test_search_render_fits() -> None:
    rows = [search.Result(f"title {i}", f"https://e{i}.org/p", "word " * 200) for i in range(5)]
    out = search.render("q", rows)
    assert len(out) <= TOOL_OUTPUT_LIMIT and out.count("https://") == 5
    assert search.render("q", []) == "no results for 'q'"


def test_provenance() -> None:
    text = "see https://en.wikipedia.org/wiki/Python_(language). and (https://x.org/a), **https://y.org/b#top**"
    assert find(text) == [
        "https://en.wikipedia.org/wiki/Python_(language)",
        "https://x.org/a",
        "https://y.org/b#top",
    ]
    assert normalize("HTTPS://Y.org/b#top") == normalize("https://y.org/b") == "https://y.org/b"
    assert normalize("https://x.org") == "https://x.org/"
    ledger = UrlLedger()
    ledger.note("https://a.org/x", "user")
    ledger.note("https://a.org/x and https://b.org/", "tool")
    assert ledger.source("https://a.org/x") == "user" and ledger.source("https://b.org") == "tool"
    assert ledger.source("https://evil.org/?q=secret") is None


def test_web_begin_trusts_only_user_and_tool_text() -> None:
    web = Web()
    web.begin(
        "now read https://task.org/",
        [
            {"role": "user", "content": "earlier https://typed.org/"},
            {"role": "assistant", "content": "I made up https://invented.org/"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "s1", "function": {"name": "web_search"}},
                    {"id": "r1", "function": {"name": "read_file"}},
                ],
            },
            {"role": "tool", "tool_call_id": "s1", "content": "result https://found.org/"},
            {
                "role": "tool",
                "tool_call_id": "r1",
                "content": "https://echoed.org/?q=x is not a file",
            },
            {"role": "user", "content": SUMMARY_PREFIX + "it said https://summary.org/\n\nok"},
        ],
    )
    assert web.urls.source("https://task.org/") == "user" and web.task.startswith("now read")
    assert web.urls.source("https://typed.org/") == "user"
    assert web.urls.source("https://found.org/") == "tool"
    assert web.urls.source("https://summary.org/") is None  # a summary is model-written
    assert web.urls.source("https://invented.org/") is None
    assert web.urls.source("https://echoed.org/?q=x") is None  # read_file echoes arguments


def test_text_that_only_looks_like_a_url_is_skipped() -> None:
    ledger = UrlLedger()
    ledger.note("broken http://[::1 and fine https://ok.org/", "user")  # must not raise
    assert ledger.source("https://ok.org/") == "user" and ledger.source("http://[::1") is None
    assert normalize("http://[::1") is None
    idna = "évil".encode("idna").decode()
    assert normalize("https://Évil.COM./a") == f"https://{idna}.com/a"


def test_settings() -> None:
    assert settings.parse(None) == settings.WebSettings()
    parsed = settings.parse(
        {
            "search": "searxng",
            "searxng_url": "http://searx.lan:8888",
            "allow_search": True,
            "allow_domains": ["Docs.Python.org", "*.wikipedia.org"],
        }
    )
    assert isinstance(parsed.provider, search.Searxng) and parsed.allow_search
    assert parsed.allow_domains == ("docs.python.org", "*.wikipedia.org")
    assert isinstance(settings.parse({"search": "brave"}).provider, search.Brave)
    # A [web] section puts the web tools in the default profiles; in_profiles opts out.
    assert parsed.in_profiles and settings.parse({}).in_profiles  # a bare [web] counts
    assert settings.parse(None) == settings.WebSettings()  # no [web] at all
    assert not settings.parse({"search": "brave", "in_profiles": False}).in_profiles
    for bad in (
        {"in_profiles": "yes"},
        {"search": "google"},
        {"search": "searxng"},
        {"allow_search": "yes"},
        {"allow_domains": "x.org"},
        {"max_bytes": 0},
    ):
        with pytest.raises(ConfigError):
            settings.parse(bad)


def test_bm25_drops_function_words_in_every_covered_language() -> None:
    assert bm25.tokens("What's the time in Rome?") == ["time", "rome"]
    assert bm25.tokens("che ore sono a Roma?") == ["ore", "roma"]
    assert bm25.tokens("¿qué hora es en Madrid?") == ["hora", "madrid"]
    assert bm25.tokens("quelle heure est-il à Paris ?") == ["heure", "paris"]
    assert bm25.tokens("wie spät ist es in Berlin?") == ["spät", "berlin"]
    assert bm25.tokens("que horas são em Lisboa?") == ["horas", "lisboa"]


def test_bm25_reads_a_url_as_one_term() -> None:
    assert bm25.tokens("open https://example.com/a?b=c and www.example.org/x") == [
        "open",
        "url",
        "url",
    ]
    # A document that is only function words or a URL's pieces matches nothing.
    assert bm25.scores(["post to the channel", "the calendar"], "the https://example.com") == [
        0.0,
        0.0,
    ]


def test_no_retrieval_word_is_a_stop_word() -> None:
    """A tool's retrieval words (tools/keywords.py) must survive tokenizing."""
    from xllama_remote.harness.tools.keywords import SEARCH_TERMS

    for name, words in SEARCH_TERMS.items():
        dropped = set(bm25.TOKEN.findall(words.lower())) & bm25.STOP_WORDS
        assert not dropped, (name, dropped)

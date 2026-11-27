# SPDX-License-Identifier: MIT
"""#46/#47: the thin web client served by the daemon."""

from __future__ import annotations

import re
from importlib import resources

import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")
from starlette.testclient import TestClient  # noqa: E402

from xllama_remote.daemon import app as app_mod  # noqa: E402

PORT = 8434
TOKEN = "t" * 43


def _client(**headers: str) -> TestClient:
    asgi = app_mod.build(
        token=TOKEN, bind="127.0.0.1", port=PORT, allowed_hosts=app_mod.loopback_hosts(PORT)
    )
    return TestClient(asgi, base_url=f"http://127.0.0.1:{PORT}", headers=headers)


def _static(name: str) -> str:
    return resources.files("xllama_remote.daemon").joinpath("static", name).read_text("utf-8")


@pytest.mark.parametrize(
    ("path", "kind"),
    [("/", "text/html"), ("/app.js", "text/javascript"), ("/app.css", "text/css")],
)
def test_the_page_loads_without_the_token_and_with_strict_headers(path: str, kind: str) -> None:
    reply = _client().get(path)
    assert reply.status_code == 200 and reply.headers["content-type"].startswith(kind)
    csp = reply.headers["content-security-policy"]
    for rule in (
        "default-src 'none'",
        "script-src 'self'",
        "connect-src 'self'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
    ):
        assert rule in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert reply.headers["x-content-type-options"] == "nosniff"
    assert reply.headers["referrer-policy"] == "no-referrer"
    assert reply.headers["x-frame-options"] == "DENY"
    assert reply.headers["cache-control"] == "no-store"


def test_the_page_keeps_the_host_and_origin_checks() -> None:
    assert _client().get("/", headers={"host": "evil.example"}).status_code == 403
    assert _client().get("/", headers={"origin": "http://evil.example"}).status_code == 403


def test_only_the_page_files_skip_the_token() -> None:
    client = _client()
    for path in ("/index.html", "/static/app.js", "/v1/sessions", "/health"):
        assert client.get(path).status_code == 401, path
    assert client.post("/", json={}).status_code == 401
    api = _client(authorization=f"Bearer {TOKEN}").get("/health")
    assert api.headers["x-content-type-options"] == "nosniff"  # the API carries them too


def test_the_html_has_no_inline_script_style_or_handlers() -> None:
    html = _static("index.html")
    assert re.findall(r"<script[^>]*>", html) == ['<script src="app.js" defer>']
    assert "</script>" in html and not re.search(
        r"<script[^>]*>\s*\S", html.replace('<script src="app.js" defer></script>', "")
    )
    assert not re.search(r"\son[a-z]+=", html) and " style=" not in html
    assert "<style" not in html


def _code(js: str) -> str:
    """The script without its comments (they name what the code avoids)."""
    js = re.sub(r"(?m)^\s*//.*$", "", js)
    return re.sub(r"(?m)\s// .*$", "", js)


def test_the_script_keeps_the_rules_of_the_page() -> None:
    js = _code(_static("app.js"))
    # Untrusted text (replies, tool output) is never parsed as HTML.
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in js, unsafe
    # The token stays in this tab's storage and the Authorization header.
    assert "localStorage" not in js and "sessionStorage" in js
    assert "Authorization" in js and "Bearer" in js
    for leak in ("location.search", "URLSearchParams", "?token", "&token", "location.hash"):
        assert leak not in js, leak
    # Events through fetch (EventSource cannot send the header), resumable.
    assert "EventSource" not in js
    assert "Last-Event-ID" in js and "getReader" in js
    # Approvals: the protocol of #42, only through the two buttons.
    assert "/approvals/" in js and '"Allow"' in js and '"Deny"' in js
    assert "allow: true" not in js  # never an allow without the user's tap
    assert "X-Xlr-Client" in js and "controller_attached" in js

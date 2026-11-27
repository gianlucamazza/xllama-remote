# SPDX-License-Identifier: MIT
"""#46/#47: the thin web client served by the daemon."""

from __future__ import annotations

import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path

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


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_script_behaves_under_a_fake_dom() -> None:
    """Session switches abort the old stream, reconnects resume after the last
    event, a failed open is never a blank page, 401 returns to the login,
    approvals answer their own session only on a tap, CRLF frames parse, and
    a duplicated tab gets its own client id (tests/daemon/web/run.js)."""
    here = Path(__file__).parent / "web"
    app = resources.files("xllama_remote.daemon").joinpath("static", "app.js")
    result = subprocess.run(
        ["node", str(here / "run.js"), str(app)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_turn_event_carries_the_question(tmp_path: Path) -> None:
    from tests.daemon.test_sessions import Console, _events, _reply, _setup, _wait_idle

    http, service, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "ciao dal telefono"})
    first = _events(http, sid)[0][1]
    assert first["type"] == "turn" and first["content"] == "ciao dal telefono"
    _wait_idle(service, sid)


def test_favicon_is_answered_empty_not_401() -> None:
    reply = _client().get("/favicon.ico")
    assert reply.status_code == 204
    assert reply.headers["cross-origin-resource-policy"] == "same-origin"

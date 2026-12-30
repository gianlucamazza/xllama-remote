# SPDX-License-Identifier: MIT
"""#46/#47/#71: the thin web client served by the daemon, and the API it uses."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path

import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")
from starlette.testclient import TestClient

from tests.conftest import needs
from tests.support.token import token_file
from xllama_remote.api.wire import CatalogItem, ModelInfo, parse_model
from xllama_remote.daemon import app as app_mod
from xllama_remote.harness import model_choice

PORT = 8434
TOKEN = "t" * 43


def _client(**headers: str) -> TestClient:
    asgi = app_mod.build(
        token=token_file(TOKEN),
        bind="127.0.0.1",
        port=PORT,
        allowed_hosts=app_mod.loopback_hosts(PORT),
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
    # #71: changes go through the daemon; delete is confirmed in the page.
    assert '"PATCH"' in js and '"DELETE"' in js and '"/v1/models"' in js
    assert not re.search(r"\b(alert|confirm|prompt)\s*\(", js)


@needs(shutil.which("node") is not None, "needs node", required_by="XLR_REQUIRE_NODE")
def test_the_script_behaves_under_a_fake_dom() -> None:
    """Session switches abort the old stream, reconnects resume after the last
    event, a failed open is never a blank page, 401 returns to the login,
    approvals answer their own session only on a tap, CRLF frames parse, a
    duplicated tab gets its own client id, and the model picker, tool profile
    and in-page delete confirmation follow the daemon (tests/daemon/web/run.js)."""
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
    from tests.support.daemon import Console, _events, _reply, _setup, _wait_idle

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


# -- #71: what the chat view's model picker, tool profile and delete rely on --


def _models() -> list[ModelInfo]:
    return [
        ModelInfo(id="m", active=True),
        ModelInfo(id="other"),
        ModelInfo(id="emb", raw={"id": "emb", "capabilities": {"embedding": True}}),
    ]


# A backend that does not say where a model came from (an older console).
NO_ORIGIN = {"origin": None, "trained_from": None}


def test_models_lists_the_chat_models_like_the_repl(tmp_path: Path) -> None:
    from tests.support.daemon import Console, _setup

    http, _, _, _ = _setup(tmp_path, Console(), models=_models())
    reply = http.get("/v1/models")
    assert reply.status_code == 200
    assert reply.json() == {
        "models": [  # chat models only, the active one first
            {"id": "m", "display": None, "active": True, "on_backend": True, "pullable": True}
            | NO_ORIGIN,
            {"id": "other", "display": None, "active": False, "on_backend": True, "pullable": True}
            | NO_ORIGIN,
        ]
    }
    unauthorized = http.get("/v1/models", headers={"authorization": "Bearer nope"})
    assert unauthorized.status_code == 401


def test_models_on_xllama_also_shows_what_is_not_downloaded(tmp_path: Path) -> None:
    from tests.support.daemon import Console, _setup

    downloadable = [
        CatalogItem("pull-me", "Pull Me", pullable=True, suggested_for="coding"),
        CatalogItem("blocked", "Blocked", pullable=False),
        CatalogItem("emb", "Embedder", role="embedding", pullable=True),
    ]
    http, _, _, _ = _setup(
        tmp_path, Console(), models=_models(), backend_kind="xllama", downloadable=downloadable
    )
    rows = http.get("/v1/models").json()["models"]
    assert [r["id"] for r in rows[:2]] == ["m", "other"]
    later = [(r["id"], r["pullable"]) for r in rows if not r["on_backend"]]
    assert later == [("blocked", False), ("pull-me", True)]  # the console's own catalogue
    assert "emb" not in {r["id"] for r in rows}
    assert {r["id"]: r["suggestion"] for r in rows if "suggestion" in r} == {"pull-me": "Coding"}


def test_models_say_what_a_trained_model_was_trained_from(tmp_path: Path) -> None:
    """xllama #1072: the row carries the model's origin and its base."""
    from tests.support.daemon import Console, _setup

    trained = parse_model(
        {
            "id": "personalized",
            "display": "Personalized (from your feedback)",
            "origin": "trained",
            "trained": {"base": "lfm25-350m", "base_source": "catalogue", "samples": 12},
        }
    )
    listed = [parse_model({"id": "m", "active": True, "origin": "catalogue"}), trained]
    http, _, _, _ = _setup(tmp_path, Console(), models=listed, backend_kind="xllama")
    rows = {r["id"]: r for r in http.get("/v1/models").json()["models"]}
    assert rows["personalized"]["origin"] == "trained"
    assert rows["personalized"]["trained_from"] == "lfm25-350m"
    assert rows["m"]["origin"] == "catalogue" and rows["m"]["trained_from"] is None


def test_models_is_empty_when_the_backend_lists_nothing(tmp_path: Path) -> None:
    from tests.support.daemon import Console, _setup

    http, _, _, _ = _setup(tmp_path, Console())  # no model_choices wired
    assert http.get("/v1/models").json() == {"models": []}
    http, _, _, _ = _setup(tmp_path, Console(), models=[])
    assert http.get("/v1/models").json() == {"models": []}


def test_a_refused_model_keeps_the_old_one_and_says_why(tmp_path: Path) -> None:
    from tests.support.daemon import Console, _setup

    http, _, store, _ = _setup(tmp_path, Console(), models=_models(), backend_kind="xllama")
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    url = f"/v1/sessions/{sid}"
    switched = http.patch(url, json={"model": "other"})
    assert switched.status_code == 200
    body = switched.json()
    assert body["model"] == "other" and body["switch"]["ok"] is True
    assert body["switch"]["previous"] == "m"
    assert store.load(sid).model == "other"
    for refused, why in (("nope", "not on this console"), ("emb", "not a chat model")):
        reply = http.patch(url, json={"model": refused})
        assert reply.status_code == 200, reply.text
        done = reply.json()
        assert done["switch"]["ok"] is False and why in done["switch"]["error"]
        assert "(model unchanged)" in done["switch"]["error"]
        assert done["model"] == "other"
    assert store.load(sid).model == "other"


def test_a_tool_profile_needs_a_trusted_folder(tmp_path: Path) -> None:
    from tests.support.daemon import Console, _setup

    work, shared = tmp_path / "work", tmp_path / "shared"
    work.mkdir()
    shared.mkdir()
    http, _, store, _ = _setup(tmp_path, Console(), trusted=lambda p: p == work.resolve())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    url = f"/v1/sessions/{sid}"
    no_folder = http.patch(url, json={"tools": "edit"})
    assert no_folder.status_code == 400 and "cwd" in no_folder.json()["error"]["message"]
    untrusted = http.patch(url, json={"tools": "edit", "cwd": str(shared)})
    assert untrusted.status_code == 409
    assert untrusted.json()["error"]["code"] == "untrusted_cwd"
    assert f"xlr trust {shared.resolve()}" in untrusted.json()["error"]["message"]
    assert store.load(sid).tools == "none" and store.load(sid).cwd is None
    applied = http.patch(url, json={"tools": "edit", "cwd": str(work)})
    assert applied.status_code == 200, applied.text
    assert applied.json()["tools"] == "edit" and applied.json()["cwd"] == str(work.resolve())
    assert store.load(sid).tools == "edit"


def test_delete_is_the_controllers_and_removes_the_session(tmp_path: Path) -> None:
    from tests.support.daemon import Console, _reply, _setup, _wait_idle

    http, service, store, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    page = {"x-xlr-client": "web-0123456789abcdef"}
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "hi"}, headers=page)
    _wait_idle(service, sid)  # the page keeps its lease for the reconnect grace
    held = http.delete(f"/v1/sessions/{sid}", headers={"x-xlr-client": "other"})
    assert held.status_code == 409 and held.json()["error"]["code"] == "controller_attached"
    assert http.delete(f"/v1/sessions/{sid}", headers=page).status_code == 204
    assert store.list() == []
    gone = http.delete(f"/v1/sessions/{sid}", headers=page)
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "not_found"


def test_a_model_list_that_cannot_be_read_is_an_error_not_an_empty_list(tmp_path: Path) -> None:
    from tests.support.daemon import Console, _setup
    from xllama_remote.api.errors import ApiUnreachableError

    http, service, _, _ = _setup(tmp_path, Console(), models=_models())

    def unreachable() -> list[model_choice.ModelChoice]:
        raise ApiUnreachableError("The backend cannot be reached.")

    service.model_choices = unreachable  # as `xlr daemon start` wires it: models() raises
    reply = http.get("/v1/models")
    assert reply.status_code == 502
    assert reply.json()["error"] == {
        "code": "backend_error",
        "message": "The backend cannot be reached.",
    }


@pytest.mark.parametrize("tools", ["none", "read"])
def test_done_names_the_sessions_model_beside_the_replys(tmp_path: Path, tools: str) -> None:
    """``model`` is what the backend's reply named (a dated id, an alias);
    ``session_model`` is the session's, which the page shows (chat and agent ends)."""
    from tests.support.daemon import Console, _events, _setup, _wait_idle
    from tests.support.sse import _sse

    chunk = {
        "object": "chat.completion.chunk",
        "model": "m-2026-01-01",
        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
    }
    console = Console(lambda _r: _sse(f"data: {json.dumps(chunk)}\n\n", "data: [DONE]\n\n"))
    http, service, _, _ = _setup(tmp_path, console, models=_models())
    body = {"tools": tools} if tools == "none" else {"tools": tools, "cwd": str(tmp_path)}
    sid = http.post("/v1/sessions", json=body).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "hi"})
    done = _events(http, sid)[-1][1]
    _wait_idle(service, sid)
    assert done["type"] == "done"
    assert done["session_model"] == "m" and done["model"] == "m-2026-01-01"

# SPDX-License-Identifier: MIT
"""End-to-end CLI behaviour against a mocked console."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from tests.conftest import BASE_URL, cli_output
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.config import resolve
from xllama_remote.cli import app
from xllama_remote.ui import doctor
from xllama_remote.ui.repl import Repl, ReplState

ORIGIN = "http://xbox.invalid:11434"
CHAT_URL = f"{BASE_URL}/chat/completions"


def _completion(text: str, finish: str = "stop") -> dict[str, Any]:
    return {
        "model": "lfm25-350m",
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }


@respx.mock
def test_chat_reads_stdin_and_prints_json(runner: CliRunner, configured_env: str) -> None:
    def _check(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["messages"][-1]["content"] == "summarize\n\nfile contents"
        return httpx.Response(200, json=_completion("short"))

    respx.post(CHAT_URL).mock(side_effect=_check)
    result = runner.invoke(app, ["chat", "summarize", "-", "--json"], input="file contents")
    assert result.exit_code == 0, cli_output(result)
    data = json.loads(result.stdout)
    assert data["content"] == "short" and data["usage"]["completion_tokens"] == 2


@respx.mock
def test_chat_warns_on_length(runner: CliRunner, configured_env: str) -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=_completion("cut", "length")))
    result = runner.invoke(app, ["chat", "long story", "--max-tokens", "4"])
    assert result.exit_code == 0
    assert "max-tokens 4" in cli_output(result)


@respx.mock
def test_chat_truncated_stream_exits_5(runner: CliRunner, configured_env: str) -> None:
    body = 'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )
    )
    result = runner.invoke(app, ["chat", "--stream", "hi"])
    assert result.exit_code == 5
    assert "Hel" in result.stdout
    assert "[DONE]" in cli_output(result)


@respx.mock
def test_chat_sessions_save_and_continue(runner: CliRunner, configured_env: str) -> None:
    sent: list[list[dict[str, Any]]] = []
    replies = iter([_completion("I am xlr."), _completion("You asked who I am.")])

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["messages"])
        return httpx.Response(200, json=next(replies))

    respx.post(CHAT_URL).mock(side_effect=handler)
    first = runner.invoke(app, ["chat", "--save", "who are you?"])
    assert first.exit_code == 0, cli_output(first)
    second = runner.invoke(app, ["chat", "-c", "what did I ask?"])
    assert second.exit_code == 0, cli_output(second)
    assert [m["content"] for m in sent[1]] == ["who are you?", "I am xlr.", "what did I ask?"]
    listed = runner.invoke(app, ["sessions", "ls", "--json"])
    items = json.loads(listed.stdout)
    assert len(items) == 1 and items[0]["messages"] == 4
    shown = runner.invoke(app, ["sessions", "show", items[0]["id"]])
    assert "You asked who I am." in shown.stdout
    assert runner.invoke(app, ["sessions", "rm", items[0]["id"]]).exit_code == 0
    assert runner.invoke(app, ["chat", "-c", "x"]).exit_code == 1


@respx.mock
def test_models_json_adds_catalogue_metadata(runner: CliRunner, configured_env: str) -> None:
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "phi4-mini", "active": True}]})
    )
    data = json.loads(runner.invoke(app, ["models", "--json"]).stdout)
    assert data == [
        {"id": "phi4-mini", "active": True, "display": "Phi-4 mini", "n_ctx": 4096, "tools": False}
    ]


@respx.mock
def test_health_pull_train_prefs_image(
    runner: CliRunner, configured_env: str, tmp_path: Path
) -> None:
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    respx.post(f"{ORIGIN}/api/pull").mock(
        return_value=httpx.Response(
            200, content='{"status":"downloading","total":4,"completed":4}\n{"status":"success"}\n'
        )
    )
    respx.get(f"{BASE_URL}/training/status").mock(
        return_value=httpx.Response(200, json={"state": "idle", "usable_samples": 3})
    )
    respx.post(f"{BASE_URL}/preferences").mock(
        return_value=httpx.Response(200, json={"ok": True, "label": "like", "path": "p.jsonl"})
    )
    png = b"\x89PNG\r\n"
    respx.post(f"{BASE_URL}/images/generations").mock(
        return_value=httpx.Response(
            200, json={"data": [{"b64_json": base64.b64encode(png).decode()}]}
        )
    )
    assert "xllama: ok" in runner.invoke(app, ["health"]).stdout
    assert "success" in runner.invoke(app, ["pull", "lfm25-350m"]).stdout
    assert "usable samples: 3" in runner.invoke(app, ["train", "status"]).stdout
    prefs = runner.invoke(app, ["prefs", "like", "--user", "hi", "--assistant", "hello"])
    assert "saved like" in prefs.stdout
    bad = runner.invoke(app, ["prefs", "meh", "--user", "a", "--assistant", "b"])
    assert bad.exit_code == 1
    out = tmp_path / "x.png"
    assert runner.invoke(app, ["image", "a cat", "-o", str(out)]).exit_code == 0
    assert out.read_bytes() == png


def test_config_profiles(runner: CliRunner, isolated_config: Path) -> None:
    r = runner.invoke(
        app,
        [
            "config",
            "--set",
            "http://a.invalid:11434",
            "--name",
            "tv",
            "--model",
            "lfm25-350m",
            "--default",
        ],
    )
    assert r.exit_code == 0, cli_output(r)
    data = json.loads(runner.invoke(app, ["config", "--json"]).stdout)
    assert data["profile"] == "tv" and data["source"] == "profile" and data["model"] == "lfm25-350m"
    assert runner.invoke(app, ["-p", "nope", "config"]).exit_code == 2


@respx.mock
def test_agent_command_json(runner: CliRunner, configured_env: str, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha\n")
    call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}
        ],
    }
    respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(
                200, json={"choices": [{"message": call, "finish_reason": "tool_calls"}]}
            ),
            httpx.Response(200, json=_completion("There is a.txt.")),
        ]
    )
    r = runner.invoke(app, ["agent", "--cwd", str(tmp_path), "--json", "what files?"])
    assert r.exit_code == 0, cli_output(r)
    data = json.loads(r.stdout)
    assert data["final"] == "There is a.txt." and data["stopped"] == "done"
    assert data["model"] == "lfm25-1.2b-instruct"
    assert any(m["role"] == "tool" and "a.txt" in m["content"] for m in data["messages"])


@respx.mock
def test_doctor_walks_layers(isolated_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XLR_BASE_URL", BASE_URL)
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=_completion(".")))
    cfg = resolve(config_path=isolated_config)
    checks = doctor.run(
        cfg, lambda: XllamaClient(BASE_URL), probe=lambda h, p, t: doctor.Check("tcp", True, "ok")
    )
    assert [c.name for c in checks] == ["config", "tcp", "health", "models", "chat"]
    assert all(c.ok for c in checks)
    down = doctor.run(
        cfg,
        lambda: XllamaClient(BASE_URL),
        probe=lambda h, p, t: doctor.Check("tcp", False, "refused", "foreground?"),
    )
    assert [c.name for c in down] == ["config", "tcp"] and not down[-1].ok


@respx.mock
def test_repl_chat_and_slash_commands() -> None:
    sent: list[list[dict[str, Any]]] = []
    sse = (
        'data: {"choices":[{"delta":{"content":"pong"}}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["messages"])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    respx.post(CHAT_URL).mock(side_effect=handler)
    lines = iter(["ping", "again", "/clear", "fresh", "/model phi4-mini", "/bogus", "/exit"])
    out, err = io.StringIO(), io.StringIO()
    state = ReplState(model="lfm25-350m")
    with XllamaClient(BASE_URL) as client:
        Repl(
            client,
            state,
            session=None,
            agent_factory=lambda s: None,  # type: ignore[arg-type,return-value]
            input_fn=lambda _p: next(lines),
            out=out,
            err=err,
        ).run()
    assert out.getvalue().count("pong") == 3
    assert [m["content"] for m in sent[1]] == ["ping", "pong", "again"]
    assert [m["content"] for m in sent[2]] == ["fresh"]
    assert state.model == "phi4-mini"
    assert "unknown or incomplete command" in err.getvalue()


def test_read_prompt_does_not_touch_stdin_when_words_given(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllama_remote.cli.common import read_prompt

    class Exploding(io.StringIO):
        def read(self, *a: object) -> str:  # type: ignore[override]
            raise AssertionError("stdin must not be read")

    monkeypatch.setattr("sys.stdin", Exploding())
    assert read_prompt(["hello", "world"]) == "hello\n\nworld"
    monkeypatch.setattr("sys.stdin", io.StringIO("piped"))
    assert read_prompt(["ctx:", "-"]) == "ctx:\n\npiped"
    monkeypatch.setattr("sys.stdin", io.StringIO("only"))
    assert read_prompt(None) == "only"


def test_plain_messages_strip_tool_turns() -> None:
    from xllama_remote.harness.context import plain_messages

    hist = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "r"},
        {"role": "assistant", "content": "a"},
    ]
    assert plain_messages(hist) == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]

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


def _convo(messages: list[dict[str, Any]]) -> list[Any]:
    """Message contents without the system prompt and the environment block."""
    return [
        m["content"]
        for m in messages
        if m["role"] != "system" and not str(m.get("content")).startswith("<environment_context>")
    ]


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
    result = runner.invoke(
        app, ["run", "-t", "none", "summarize", "-", "-o", "json"], input="file contents"
    )
    assert result.exit_code == 0, cli_output(result)
    data = json.loads(result.stdout)
    assert data["final"] == "short" and data["usage"]["completion_tokens"] == 2


@respx.mock
def test_chat_warns_on_length(runner: CliRunner, configured_env: str) -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=_completion("cut", "length")))
    result = runner.invoke(app, ["run", "-t", "none", "long story", "--max-tokens", "4"])
    assert result.exit_code == 0
    assert "max_tokens 4 (--max-tokens)" in cli_output(result)


@respx.mock
def test_chat_truncated_stream_exits_5(runner: CliRunner, configured_env: str) -> None:
    body = 'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )
    )
    result = runner.invoke(app, ["run", "-t", "none", "--stream", "hi"])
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
    first = runner.invoke(app, ["run", "-t", "none", "--save", "who are you?"])
    assert first.exit_code == 0, cli_output(first)
    second = runner.invoke(app, ["run", "-t", "none", "-c", "what did I ask?"])
    assert second.exit_code == 0, cli_output(second)
    assert _convo(sent[1]) == ["who are you?", "I am xlr.", "what did I ask?"]
    assert sent[1][0]["role"] == "system"
    listed = runner.invoke(app, ["sessions", "ls", "--json"])
    items = json.loads(listed.stdout)
    # environment block, question, answer per turn; the title is the first question
    assert len(items) == 1 and items[0]["messages"] == 6
    assert items[0]["title"] == "who are you?"
    shown = runner.invoke(app, ["sessions", "show", items[0]["id"]])
    assert "You asked who I am." in shown.stdout
    assert runner.invoke(app, ["sessions", "rm", items[0]["id"]]).exit_code == 0
    assert runner.invoke(app, ["run", "-t", "none", "-c", "x"]).exit_code == 1


@respx.mock
def test_models_json_adds_catalogue_metadata(runner: CliRunner, configured_env: str) -> None:
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "phi4-mini", "active": True}]})
    )
    data = json.loads(runner.invoke(app, ["model", "ls", "--json"]).stdout)
    assert len(data) == 1
    row = data[0]
    assert (row["id"], row["active"], row["display"], row["kind"]) == (
        "phi4-mini",
        True,
        "Phi-4 mini",
        "gguf",
    )
    assert row["n_ctx"] == 4096 and row["sources"]["n_ctx"] == "xllama"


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
    assert "success" in runner.invoke(app, ["model", "pull", "lfm25-350m"]).stdout
    assert "usable samples: 3" in runner.invoke(app, ["train", "status"]).stdout
    prefs = runner.invoke(app, ["train", "prefs", "like", "--user", "hi", "--assistant", "hello"])
    assert "saved like" in prefs.stdout
    bad = runner.invoke(app, ["train", "prefs", "meh", "--user", "a", "--assistant", "b"])
    assert bad.exit_code == 1
    out = tmp_path / "x.png"
    assert runner.invoke(app, ["image", "a cat", "-o", str(out)]).exit_code == 0
    assert out.read_bytes() == png


def test_config_profiles(runner: CliRunner, isolated_config: Path) -> None:
    add = ["config", "profile", "add", "tv", "http://a.invalid:11434", "-m", "lfm25-350m"]
    r = runner.invoke(app, [*add, "--default"])
    assert r.exit_code == 0, cli_output(r)
    data = json.loads(runner.invoke(app, ["config", "show", "--json"]).stdout)
    assert data["profile"] == "tv" and data["source"] == "profile" and data["model"] == "lfm25-350m"
    assert runner.invoke(app, ["-p", "nope", "config", "show"]).exit_code == 2
    assert (
        runner.invoke(app, ["config", "profile", "add", "lab", "http://b.invalid"]).exit_code == 0
    )
    assert runner.invoke(app, ["config", "use", "lab"]).exit_code == 0
    assert "lab" in json.loads(runner.invoke(app, ["config", "show", "--json"]).stdout)["profile"]
    assert runner.invoke(app, ["config", "use", "zzz"]).exit_code == 2
    assert runner.invoke(app, ["config", "profile", "rm", "lab"]).exit_code == 0
    listed = json.loads(runner.invoke(app, ["config", "profile", "ls", "--json"]).stdout)
    assert listed["default"] is None and list(listed["profiles"]) == ["tv"]


@respx.mock
def test_model_show_and_stream_json(runner: CliRunner, configured_env: str) -> None:
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    shown = json.loads(runner.invoke(app, ["model", "show", "lfm25-350m", "--json"]).stdout)
    assert shown["on_backend"] and shown["active"] and shown["tools"] and shown["n_ctx"] == 2048
    assert shown["languages"][:2] == ["en", "ar"] and shown["temperature"] == 0.1
    missing = json.loads(runner.invoke(app, ["model", "show", "phi4-mini", "--json"]).stdout)
    assert missing["on_backend"] is False and missing["n_ctx"] == 4096
    sse = (
        'data: {"choices":[{"delta":{"content":"he"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"y"}}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
        '"usage":{"completion_tokens":2}}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
    )
    r = runner.invoke(app, ["run", "-t", "none", "-o", "stream-json", "hi"])
    lines = [json.loads(line) for line in r.stdout.splitlines()]
    assert [ln["type"] for ln in lines] == ["text", "text", "result"]
    assert lines[-1]["final"] == "hey" and lines[-1]["usage"]["completion_tokens"] == 2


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
    r = runner.invoke(app, ["run", "--cwd", str(tmp_path), "-o", "json", "what files?"])
    assert r.exit_code == 0, cli_output(r)
    data = json.loads(r.stdout)
    assert data["final"] == "There is a.txt." and data["stopped"] == "done"
    assert data["model"] == "lfm25-350m"  # from XLR_MODEL; no default model in code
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
    assert [c.name for c in checks] == ["config", "sandbox", "tcp", "health", "models", "chat"]
    assert all(c.ok for c in checks)
    down = doctor.run(
        cfg,
        lambda: XllamaClient(BASE_URL),
        probe=lambda h, p, t: doctor.Check("tcp", False, "refused", "foreground?"),
    )
    assert [c.name for c in down] == ["config", "sandbox", "tcp"] and not down[-1].ok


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
    state = ReplState(model="lfm25-350m", tools="none")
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
    assert _convo(sent[1]) == ["ping", "pong", "again"]
    assert _convo(sent[2]) == ["fresh"]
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


@respx.mock
def test_pull_fixes_case_and_reports_catalogue_404(runner: CliRunner, configured_env: str) -> None:
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["model"])
        return httpx.Response(404, json={"error": "model is not in the bundled catalogue"})

    respx.post(f"{ORIGIN}/api/pull").mock(side_effect=handler)
    r = runner.invoke(app, ["model", "pull", "lfm25-8B-a1b"])
    text = cli_output(r)
    assert sent == ["lfm25-8b-a1b"]
    assert "using catalogue id lfm25-8b-a1b" in text
    assert "bundled catalogue" in text and "base URL" not in text
    r = runner.invoke(app, ["model", "pull", "lfm25-35m"])
    assert "Did you mean: lfm25-350m" in cli_output(r)


def test_every_command_help_renders(runner: CliRunner) -> None:
    """Rich markup in a help string (e.g. ``[/v1]``) crashes --help."""
    import click
    import typer.main

    def walk(cmd: click.Command, path: list[str]) -> list[list[str]]:
        found = [path]
        if isinstance(cmd, click.Group):
            for name, sub in cmd.commands.items():
                found += walk(sub, [*path, name])
        return found

    for path in walk(typer.main.get_command(app), []):
        result = runner.invoke(app, [*path, "--help"])
        assert result.exit_code == 0, (path, result.output)


@respx.mock
def test_model_eval_repeat_prints_interval_and_noise_verdict(
    runner: CliRunner, configured_env: str, tmp_path: Path
) -> None:
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    respx.get(url__regex=r".*/health$").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    msg = {"role": "assistant", "content": "Ciao!"}
    respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": msg, "finish_reason": "stop"}]}
        )
    )
    args = ["model", "eval", "--only", "irrelevance", "--repeat", "2"]
    first = runner.invoke(app, [*args, "--json"])
    assert first.exit_code == 0, cli_output(first)
    data = json.loads(first.stdout)
    assert data["trials"] == 2 and data["summary"]["pass_all_trials"].endswith("/26")
    baseline = tmp_path / "base.json"
    baseline.write_text(first.stdout)
    second = runner.invoke(app, [*args, "--compare", str(baseline)])
    assert second.exit_code == 0, cli_output(second)
    assert "95% CI" in second.stdout and "within noise" in second.stdout


def test_doctor_health_line_names_version_and_capabilities() -> None:
    health = {
        "status": "ok",
        "service": "xllama",
        "version": "1.8.1.1908",
        "api": 1,
        "capabilities": {"tools": True, "cached_tokens": True, "images": False},
    }
    assert doctor.describe_health(health) == "xllama 1.8.1.1908 (api 1): cached_tokens, tools"
    assert doctor.describe_health({"status": "ok", "service": "xllama"}).startswith("xllama: ")


@respx.mock
def test_doctor_and_model_pick_skip_an_active_embedding_model(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch, runner: CliRunner
) -> None:
    """After `xlr embed` the console's resident model is the embedder."""
    monkeypatch.setenv("XLR_BASE_URL", BASE_URL)
    monkeypatch.delenv("XLR_MODEL", raising=False)
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    listed = [{"id": "embed-bge-m3", "active": True}, {"id": "lfm25-350m"}]
    respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json={"data": listed}))
    chat = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=_completion(".")))
    cfg = resolve(config_path=isolated_config)
    checks = doctor.run(
        cfg, lambda: XllamaClient(BASE_URL), probe=lambda h, p, t: doctor.Check("tcp", True, "ok")
    )
    assert checks[-1].name == "chat" and checks[-1].detail.startswith("lfm25-350m")
    result = runner.invoke(app, ["run", "-t", "none", "ping"])
    assert result.exit_code == 0, cli_output(result)
    assert json.loads(chat.calls.last.request.content)["model"] == "lfm25-350m"
    shown = runner.invoke(app, ["model", "ls"])
    assert "embed-bge-m3  [active, embedding]" in shown.stdout


@respx.mock
def test_a_bad_model_override_is_a_config_error(
    runner: CliRunner, configured_env: str, isolated_config: Path
) -> None:
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    isolated_config.write_text('[models."lfm25-350m"]\ntools = "false"\n')
    result = runner.invoke(app, ["model", "show", "lfm25-350m", "--json"])
    assert result.exit_code == 2
    assert "tools must be true or false" in cli_output(result)

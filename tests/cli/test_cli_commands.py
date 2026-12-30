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
from xllama_remote.api.audio import wav_bytes
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.config import resolve
from xllama_remote.api.wire import ModelInfo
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


def _is_warm(request: httpx.Request) -> bool:
    """A prompt warm-up (SessionRuntime.warm): one token, not streamed."""
    body = json.loads(request.content)
    return body.get("max_tokens") == 1 and not body.get("stream")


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
    assert data["warnings"] == []
    [step] = data["trace"]
    assert step["step"] == 1 and step["tool_calls"] == 0 and step["empty"] is False


@respx.mock
@pytest.mark.parametrize("tools", ["none", "read"])
def test_console_budget_leaves_room_for_the_answer(
    runner: CliRunner, configured_env: str, tools: str
) -> None:
    respx.get(f"{ORIGIN}/health").respond(
        json={"service": "xllama", "capabilities": {"reasoning_budget": True}}
    )
    entry = {
        "id": "lfm25-350m",
        "capabilities": {"tools": True, "reasoning": True, "reasoning_budget": True},
    }
    respx.get(f"{BASE_URL}/models").respond(json={"data": [entry]})
    route = respx.post(CHAT_URL).respond(json=_completion("short"))
    result = runner.invoke(app, ["run", "-t", tools, "hello", "-o", "json"])
    assert result.exit_code == 0, cli_output(result)
    body = json.loads(route.calls.last.request.content)
    assert 0 < body["reasoning_budget_tokens"] < body["max_tokens"]
    assert body["max_tokens"] <= 1536


@respx.mock
def test_chat_json_counts_a_reasoning_only_reply_as_empty(
    runner: CliRunner, configured_env: str
) -> None:
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(200, json=_completion("<think>hmm</think>"))
    )
    result = runner.invoke(app, ["run", "-t", "none", "hi", "-o", "json"])
    assert result.exit_code == 0, cli_output(result)
    assert json.loads(result.stdout)["trace"][0]["empty"] is True


@respx.mock
def test_chat_warns_on_length(runner: CliRunner, configured_env: str) -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=_completion("cut", "length")))
    result = runner.invoke(app, ["run", "-t", "none", "long story", "--max-tokens", "4"])
    assert result.exit_code == 1  # cut off: truncated, not done
    assert "max_tokens 4 (--max-tokens)" in cli_output(result)
    as_json = runner.invoke(
        app, ["run", "-t", "none", "long story", "--max-tokens", "4", "-o", "json"]
    )
    assert json.loads(as_json.stdout)["stopped"] == "truncated" and as_json.exit_code == 1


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
    # question and answer per turn (lfm25-350m keeps its environment block in
    # the system message, which is never stored); the title is the first question
    assert len(items) == 1 and items[0]["messages"] == 4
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
    assert shown["top_k"] is None and shown["sampling_ignored"] == []  # temperature is standard
    assert shown["environment"] == "system" and shown["sources"]["environment"] == "xllama"
    text = runner.invoke(app, ["model", "show", "lfm25-350m"]).stdout
    assert "environment: system  [xllama]" in text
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
            agent_factory=lambda s: None,
            input_fn=lambda _p: next(lines),
            out=out,
            err=err,
        ).run()
    assert out.getvalue().count("pong") == 3
    assert _convo(sent[1]) == ["ping", "pong", "again"]
    assert _convo(sent[2]) == ["fresh"]
    assert state.model == "phi4-mini"
    assert "unknown command: /bogus (try /help)" in err.getvalue()
    assert "File access is off" in err.getvalue()
    chat_system = sent[0][0]["content"]
    assert "No tools are available" in chat_system  # the model is told too
    assert "/tools" not in chat_system  # the prompt states capabilities; the UI says how


def test_read_prompt_does_not_touch_stdin_when_words_given(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllama_remote.cli.state import read_prompt

    class Exploding(io.StringIO):
        def read(self, *a: object) -> str:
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


CATALOG_HEALTH = {
    "status": "ok",
    "service": "xllama",
    "capabilities": {"catalog": True, "pull": True},
}


@respx.mock
def test_pull_takes_the_consoles_catalogue_spelling_and_reports_its_404(
    runner: CliRunner, configured_env: str
) -> None:
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["model"])
        return httpx.Response(404, json={"error": "model is not in the bundled catalogue"})

    respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(200, json=CATALOG_HEALTH))
    respx.get(f"{ORIGIN}/api/catalog").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"id": "lfm25-8b-a1b", "pullable": True},
                    {"id": "lfm25-350m", "pullable": True},
                    {"id": "big-one", "pullable": False},
                ]
            },
        )
    )
    respx.post(f"{ORIGIN}/api/pull").mock(side_effect=handler)
    # Read only for an id the catalogue lacks (is it a trained model?).
    respx.get(f"{ORIGIN}/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m"}]})
    )
    text = cli_output(runner.invoke(app, ["model", "pull", "lfm25-8B-a1b"]))
    assert sent == ["lfm25-8b-a1b"]
    assert "using catalogue id lfm25-8b-a1b" in text
    assert "bundled catalogue" in text and "base URL" not in text
    assert "Did you mean: lfm25-350m" in cli_output(
        runner.invoke(app, ["model", "pull", "lfm25-35m"])
    )
    refused = cli_output(runner.invoke(app, ["model", "pull", "big-one"]))
    assert "not downloadable now" in refused


TRAINED_ENTRY = {
    "id": "personalized",
    "object": "model",
    "created": 0,
    "owned_by": "xllama",
    "display": "Personalized (from your feedback)",
    "kind": "gguf",
    "role": "",
    "origin": "trained",
    "trained": {
        "base": "lfm25-350m",
        "base_source": "catalogue",
        "method": "partial_ft",
        "created": "2026-12-01T21:00:00Z",
        "samples": 12,
    },
    "capabilities": {"tools": True},
}


@respx.mock
def test_pull_of_a_model_trained_on_the_console_says_it_cannot_be_pulled(
    runner: CliRunner, configured_env: str
) -> None:
    """xllama #1072: a trained model is no catalogue id; no pull is sent."""
    respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(200, json=CATALOG_HEALTH))
    respx.get(f"{ORIGIN}/api/catalog").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "pullable": True}]})
    )
    respx.get(f"{ORIGIN}/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m"}, TRAINED_ENTRY]})
    )
    pull = respx.post(f"{ORIGIN}/api/pull").mock(return_value=httpx.Response(500))
    result = runner.invoke(app, ["model", "pull", "personalized"])
    text = cli_output(result)
    assert result.exit_code != 0 and not pull.called
    assert "trained on the console (from lfm25-350m)" in text and "cannot be pulled" in text
    assert "not in the console's catalogue" not in text


@respx.mock
def test_pull_of_a_trained_model_is_refused_when_the_catalogue_is_empty(
    runner: CliRunner, configured_env: str
) -> None:
    """An empty or unreadable catalogue still asks /v1/models before pulling."""
    respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(200, json=CATALOG_HEALTH))
    respx.get(f"{ORIGIN}/api/catalog").mock(return_value=httpx.Response(200, json={"data": []}))
    respx.get(f"{ORIGIN}/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [TRAINED_ENTRY]})
    )
    pull = respx.post(f"{ORIGIN}/api/pull").mock(return_value=httpx.Response(500))
    text = cli_output(runner.invoke(app, ["model", "pull", "personalized"]))
    assert not pull.called and "cannot be pulled" in text


@respx.mock
def test_pull_on_a_console_without_a_catalogue_sends_the_id_as_typed(
    runner: CliRunner, configured_env: str
) -> None:
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["model"])
        return httpx.Response(404, json={"error": "model is not in the bundled catalogue"})

    old = {"status": "ok", "service": "xllama", "capabilities": {"pull": True}}
    respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(200, json=old))
    respx.post(f"{ORIGIN}/api/pull").mock(side_effect=handler)
    text = cli_output(runner.invoke(app, ["model", "pull", "lfm25-8B-a1b"]))
    assert sent == ["lfm25-8B-a1b"] and "catalogue id" not in text and "Did you mean" not in text


def test_every_command_help_renders(runner: CliRunner) -> None:
    """Rich markup in a help string (e.g. ``[/v1]``) crashes --help."""
    import typer.main

    def walk(cmd: Any, path: list[str]) -> list[list[str]]:
        found = [path]
        for name, sub in getattr(cmd, "commands", {}).items():
            found += walk(sub, [*path, name])
        return found

    paths = walk(typer.main.get_command(app), [])
    assert ["sessions", "resume"] in paths
    for path in paths:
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
    # A baseline of another suite version is refused before anything runs.
    calls = respx.calls.call_count
    older = tmp_path / "older.json"
    older.write_text(json.dumps({**data, "suite_version": "v1"}))
    third = runner.invoke(app, [*args, "--compare", str(older)])
    assert third.exit_code != 0 and "suite v1 and this run is suite v1.2" in cli_output(third)
    assert respx.calls.call_count == calls  # not even the model list


@respx.mock
def test_model_eval_task_suite_prints_the_outcome_lines(
    runner: CliRunner, configured_env: str
) -> None:
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    respx.get(url__regex=r".*/health$").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    msg = {"role": "assistant", "content": "It is a calculator; run python3 -m unittest."}
    respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": msg, "finish_reason": "stop"}]}
        )
    )
    result = runner.invoke(app, ["model", "eval", "--suite", "task", "--only", "inspect"])
    assert result.exit_code == 0, cli_output(result)
    # A plausible answer without reading the project does not pass.
    assert "suite task: 0/2" in result.stdout
    assert "task_finished: 2/2" in result.stdout and "retrieval_recall" not in result.stdout
    assert "looked=no stopped=done steps=1" in result.stderr
    bad = runner.invoke(app, ["model", "eval", "--suite", "nope"])
    assert bad.exit_code != 0 and "Unknown suite" in cli_output(bad)


@respx.mock
def test_repl_continue_no_save_leaves_the_existing_session_intact(
    runner: CliRunner, configured_env: str, tmp_path: Path
) -> None:
    from xllama_remote.harness.sessions import SessionStore

    session = SessionStore(tmp_path / "sessions").create(model="lfm25-350m")
    session.append({"role": "user", "content": "prior message"})
    session.append({"role": "assistant", "content": "prior answer"})
    original = session.path.read_bytes()
    respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json={"data": []}))
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )

    def check(request: httpx.Request) -> httpx.Response:
        assert _convo(json.loads(request.content)["messages"]) == [
            "prior message",
            "prior answer",
            "fresh message",
        ]
        return httpx.Response(200, json=_completion("fresh answer"))

    respx.post(CHAT_URL).mock(side_effect=check)
    result = runner.invoke(
        app, ["-t", "none", "-c", "--no-save"], input="fresh message\n/clear\n/exit\n"
    )
    assert result.exit_code == 0, cli_output(result)
    assert "fresh answer" in result.stdout
    assert session.path.read_bytes() == original
    # a different model for this run is not written into the header either
    other = runner.invoke(
        app, ["-t", "none", "-c", "--no-save", "-m", "lfm25-1.2b-instruct"], input="/exit\n"
    )
    assert other.exit_code == 0, cli_output(other)
    assert session.path.read_bytes() == original


@respx.mock
def test_repl_saves_effective_model_and_resume_can_override_it(
    runner: CliRunner, configured_env: str, tmp_path: Path
) -> None:
    from xllama_remote.harness.sessions import SessionStore

    respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json={"data": []}))
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    reply = _completion("answer kept private at startup")
    reply["model"] = "resolved-model"
    received = []
    warmed = []

    def answer(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        (warmed if _is_warm(request) else received).append(model)
        return httpx.Response(200, json=reply)

    respx.post(CHAT_URL).mock(side_effect=answer)
    first = runner.invoke(app, ["-t", "none"], input="/model alias\nhi\n/exit\n")
    assert first.exit_code == 0, cli_output(first)
    session = SessionStore(tmp_path / "sessions").latest()
    assert session is not None and session.model == "resolved-model"
    assert received == ["alias"]
    # One warm-up at start and one after /model. The first reads the model
    # when its thread runs, so if /model came first it warms "alias" too.
    assert len(warmed) == 2 and warmed[0] in ("lfm25-350m", "alias") and warmed[1] == "alias"

    resume_args = ["sessions", "resume", session.id, "-t", "none"]
    resumed = runner.invoke(app, resume_args, input="/status\n/exit\n")
    assert resumed.exit_code == 0, cli_output(resumed)
    assert "resolved-model" in resumed.stdout and "No completed turn" in resumed.stdout
    assert "answer kept private" not in cli_output(resumed)

    override = runner.invoke(app, [*resume_args, "-m", "explicit"], input="/status\n/exit\n")
    assert override.exit_code == 0, cli_output(override)
    assert "Model: explicit" in override.stdout
    assert received == ["alias"]


@respx.mock
def test_repl_status_uses_reported_agent_usage(runner: CliRunner, configured_env: str) -> None:
    respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json={"data": []}))
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    reply = _completion("agent answer")
    reply["model"] = "agent-model"
    reply["usage"]["completion_tokens_details"] = {"reasoning_tokens": 1}
    respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=reply))

    result = runner.invoke(app, ["--no-save"], input="hello\n/status\n/exit\n")
    assert result.exit_code == 0, cli_output(result)
    assert "Last turn (agent-model" in result.stdout
    assert "prompt 3 · completion 2 · cached — · reasoning 1" in result.stdout


def test_session_picker_requires_tty_and_own_selection(runner: CliRunner) -> None:
    missing_tty = runner.invoke(app, ["sessions", "resume", "--pick"])
    conflict = runner.invoke(app, ["sessions", "resume", "existing", "--pick"])
    assert missing_tty.exit_code == 2 and "interactive terminal" in cli_output(missing_tty)
    assert conflict.exit_code == 2 and "cannot be combined" in cli_output(conflict)


@respx.mock
def test_repl_cancel_confirmation_stops_turn_and_returns_to_prompt(
    runner: CliRunner, configured_env: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import typer

    from xllama_remote.cli import state

    monkeypatch.setattr(state.output, "is_tty", lambda _stream: True)

    def cancel(_label: str, **options: Any) -> bool:
        assert options["default"] is False
        raise typer.Abort()

    monkeypatch.setattr(typer, "confirm", cancel)
    respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json={"data": []}))
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    calls = [
        {
            "id": f"c{i}",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json.dumps({"path": f"{i}.txt", "content": "do not write"}),
            },
        }
        for i in range(2)
    ]
    route = respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"tool_calls": calls}, "finish_reason": "tool_calls"}]},
        )
    )
    result = runner.invoke(
        app,
        ["--plain-repl", "--no-save", "-t", "edit", "--cwd", str(tmp_path)],
        input="write a file\n/status\n/exit\n",
    )
    assert result.exit_code == 0, cli_output(result)
    assert "? Allow write_file on 0.txt" in result.stderr  # path relative to --cwd
    assert "  interrupted" in result.stderr and "No completed turn" in result.stdout
    turns = [call for call in route.calls if not _is_warm(call.request)]
    assert len(turns) == 1 and not list(tmp_path.glob("*.txt"))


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
    assert "embed-bge-m3  loaded · embedding  BGE-M3" in shown.stdout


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


def test_model_completion_offers_chat_models_only() -> None:
    from xllama_remote.api.wire import ModelInfo
    from xllama_remote.cli.state import State

    st = State()
    st._models = [ModelInfo("lfm25-350m"), ModelInfo("embed-bge-m3"), ModelInfo("sd-turbo-fp16")]
    assert st.cached_model_ids() == ("lfm25-350m",)


@respx.mock
def test_startup_model_is_checked_against_the_backend(
    runner: CliRunner, configured_env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("XLR_MODEL", raising=False)
    respx.get(url__regex=r".*/health$").mock(return_value=httpx.Response(404))
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    chat = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=_completion("hi")))
    bad = runner.invoke(app, ["run", "-t", "none", "-m", "lfm25-35m", "ping"])
    assert bad.exit_code == 2 and "did you mean lfm25-350m" in cli_output(bad)
    assert not chat.called
    fixed = runner.invoke(app, ["run", "-t", "none", "-m", "LFM25-350M", "ping"])
    assert fixed.exit_code == 0, cli_output(fixed)
    assert json.loads(chat.calls.last.request.content)["model"] == "lfm25-350m"


def test_a_resumed_sessions_missing_model_falls_back_with_a_note(
    configured_env: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from xllama_remote.cli.state import State

    st = State()
    st._models = [ModelInfo("lfm25-350m", active=True)]
    monkeypatch.setattr(State, "backend", lambda self, client: "xllama")
    monkeypatch.delenv("XLR_MODEL", raising=False)
    chosen = st.pick_model(None, None, session_model="gone-model")
    assert chosen == "lfm25-350m"
    assert "gone-model is not on this console" in capsys.readouterr().err


@respx.mock
def test_run_temperature_reaches_the_agent_request(
    runner: CliRunner, configured_env: str, tmp_path: Path
) -> None:
    """--temperature used to reach only the plain-chat path; with tools it was dropped."""
    respx.get(f"{BASE_URL.removesuffix('/v1')}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    sent: list[dict[str, Any]] = []

    def _reply(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("done"))

    respx.post(CHAT_URL).mock(side_effect=_reply)
    result = runner.invoke(
        app,
        [
            "run",
            "-t",
            "read",
            "--trust",
            "--no-daemon",
            "--cwd",
            str(tmp_path),
            "--temperature",
            "0.3",
            "hi",
        ],
    )
    assert result.exit_code == 0, cli_output(result)
    assert sent and sent[0]["temperature"] == 0.3 and sent[0].get("tools")


@pytest.mark.parametrize(
    ("args", "profile"),
    [([], "auto"), (["-t", "none"], "none")],
)
@respx.mock(assert_all_called=False)
def test_repl_starts_with_configured_tools(
    runner: CliRunner, configured_env: str, isolated_config: Path, args: list[str], profile: str
) -> None:
    isolated_config.write_text('[agent]\ninteractive_tools = "auto"\n')
    respx.get(f"{BASE_URL}/models").respond(json={"data": [{"id": "lfm25-350m"}]})
    respx.get(f"{ORIGIN}/health").respond(json={"service": "xllama", "status": "ok"})
    result = runner.invoke(app, ["--plain-repl", "--no-save", *args], input="/tools\n/exit\n")
    assert result.exit_code == 0, cli_output(result)
    assert f"tools: {profile} · profiles:" in cli_output(result)


def test_invalid_interactive_tools_reports_config_key(
    runner: CliRunner, configured_env: str, isolated_config: Path
) -> None:
    isolated_config.write_text("[agent]\ninteractive_tools = false\n")
    result = runner.invoke(app, ["--plain-repl", "--no-save"])
    assert result.exit_code == 2 and "interactive_tools" in cli_output(result)


@respx.mock(assert_all_called=False)
def test_resume_preserves_workspace_and_explicit_preferences(
    runner: CliRunner, isolated_config: Path, configured_env: str, tmp_path: Path
) -> None:
    from xllama_remote.harness.sessions import SessionStore

    work = tmp_path / "workspace"
    work.mkdir()
    isolated_config.write_text('language = "it"\n[agent]\ninteractive_tools = "auto"\n')
    respx.get(f"{BASE_URL}/models").respond(json={"data": [{"id": "lfm25-350m"}]})
    respx.get(f"{ORIGIN}/health").respond(json={"service": "xllama", "status": "ok"})
    first = runner.invoke(
        app, ["--cwd", str(work)], input="/tools none\n/lang auto\n/thinking on\n/exit\n"
    )
    assert first.exit_code == 0, cli_output(first)
    session = SessionStore().latest()
    assert session is not None
    assert (session.cwd, session.tools, session.language, session.show_thinking) == (
        str(work),
        "none",
        "auto",
        True,
    )
    original = session.path.read_bytes()
    resumed = runner.invoke(
        app, ["-c", "--no-save"], input="/status\n/lang en\n/thinking off\n/exit\n"
    )
    assert resumed.exit_code == 0, cli_output(resumed)
    assert "Tools: none · Language: auto" in resumed.stdout
    assert session.path.read_bytes() == original
    changed = runner.invoke(
        app,
        ["sessions", "resume", session.id, "-t", "edit", "--cwd", str(tmp_path)],
        input="/lang de\n/clear\n/exit\n",
    )
    assert changed.exit_code == 0, cli_output(changed)
    updated = SessionStore().load(session.id)
    assert (updated.cwd, updated.tools, updated.language, updated.show_thinking) == (
        str(tmp_path),
        "edit",
        "de",
        True,
    )


# -- embed, train prefs, mcp ls, doctor ---------------------------------------

EMBED_URL = f"{BASE_URL}/embeddings"
HEALTHY = {"status": "ok", "service": "xllama"}


def _embedding(n: int) -> dict[str, Any]:
    data = [{"index": i, "embedding": [0.5, -0.25, 0.125, 1.0, 2.0]} for i in range(n)]
    return {"object": "list", "model": "embed-bge-m3", "data": data}


@respx.mock
def test_embed_sends_inputs_and_prints_vectors(runner: CliRunner, configured_env: str) -> None:
    route = respx.post(EMBED_URL).mock(
        side_effect=lambda r: httpx.Response(
            200, json=_embedding(len(json.loads(r.content)["input"]))
        )
    )
    r = runner.invoke(app, ["embed", "-m", "embed-bge-m3", "--dimensions", "5", "a", "b"])
    assert r.exit_code == 0, cli_output(r)
    assert json.loads(route.calls.last.request.content) == {
        "input": ["a", "b"],
        "encoding_format": "float",
        "model": "embed-bge-m3",
        "dimensions": 5,
    }
    assert r.stdout.splitlines() == [
        "[0] dim=5 [0.5000, -0.2500, 0.1250, 1.0000, …]",
        "[1] dim=5 [0.5000, -0.2500, 0.1250, 1.0000, …]",
    ]
    # Stdin: one input per non-blank line; --json prints the body as is.
    piped = runner.invoke(app, ["embed", "-m", "embed-bge-m3", "--json"], input="x\n\ny\n")
    assert piped.exit_code == 0, cli_output(piped)
    assert json.loads(route.calls.last.request.content)["input"] == ["x", "y"]
    assert json.loads(piped.stdout) == _embedding(2)


@respx.mock
def test_embed_one_input_is_sent_as_a_string_and_errors_keep_their_exit_code(
    runner: CliRunner, configured_env: str
) -> None:
    route = respx.post(EMBED_URL).mock(return_value=httpx.Response(200, json=_embedding(1)))
    r = runner.invoke(app, ["embed", "solo"])
    assert r.exit_code == 0, cli_output(r)
    body = json.loads(route.calls.last.request.content)
    assert body["input"] == "solo" and body["model"] == "lfm25-350m"  # XLR_MODEL
    assert "dimensions" not in body
    route.mock(side_effect=httpx.ConnectError("refused"))
    assert runner.invoke(app, ["embed", "solo"]).exit_code == 3  # unreachable


@respx.mock
def test_train_prefs_json_correction_and_capability_check(
    runner: CliRunner, configured_env: str
) -> None:
    health = respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(200, json=HEALTHY))
    saved = {"ok": True, "label": "correction", "path": "prefs.jsonl"}
    route = respx.post(f"{BASE_URL}/preferences").mock(return_value=httpx.Response(200, json=saved))
    args = ["train", "prefs", "correction", "--user", "2+2?", "--assistant", "5"]
    r = runner.invoke(app, [*args, "--preferred", "4", "--json"])
    assert r.exit_code == 0, cli_output(r)
    assert json.loads(r.stdout) == saved
    assert json.loads(route.calls.last.request.content) == {
        "label": "correction",
        "messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "5"}],
        "preferred_assistant": "4",
    }
    # A console that reports its capabilities without preferences is refused
    # before anything is sent (usage error, like any unsupported feature).
    health.mock(
        return_value=httpx.Response(200, json={**HEALTHY, "capabilities": {"preferences": False}})
    )
    refused = runner.invoke(app, args)
    assert refused.exit_code == 2
    assert "'prefs' capability" in cli_output(refused)
    assert route.call_count == 1


def test_mcp_ls_without_servers(runner: CliRunner, isolated_config: Path) -> None:
    empty = runner.invoke(app, ["mcp", "ls"])
    assert empty.exit_code == 0, cli_output(empty)
    assert "No MCP servers configured" in empty.stdout
    assert json.loads(runner.invoke(app, ["mcp", "ls", "--json"]).stdout) == []
    isolated_config.write_text('[mcp.servers.x]\ncommand = "not a list"\n')
    bad = runner.invoke(app, ["mcp", "ls"])
    assert bad.exit_code == 2 and "list of strings" in cli_output(bad)


class _Socket:
    def __enter__(self) -> _Socket:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass


@respx.mock
def test_doctor_command_healthy_console(
    runner: CliRunner, configured_env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[tuple[str, int]] = []

    def connect(address: tuple[str, int], timeout: float) -> _Socket:
        opened.append(address)
        return _Socket()

    monkeypatch.setattr("xllama_remote.ui.doctor.socket.create_connection", connect)
    respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(200, json=HEALTHY))
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    chat = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=_completion(".")))
    r = runner.invoke(app, ["doctor", "--json"])
    assert r.exit_code == 0, cli_output(r)
    checks = json.loads(r.stdout)
    names = [c["name"] for c in checks]
    assert names == ["config", "sandbox", "web", "tcp", "health", "models", "chat"]
    assert all(c["ok"] for c in checks) and opened == [("xbox.invalid", 11434)]
    assert checks[0]["detail"] == f"{BASE_URL} (from env)"
    assert checks[-1]["detail"].startswith("lfm25-350m: 1 token in ")
    sent = json.loads(chat.calls.last.request.content)
    assert sent["model"] == "lfm25-350m" and sent["max_tokens"] == 1
    text = runner.invoke(app, ["doctor"])
    assert text.exit_code == 0, cli_output(text)
    assert [line.split()[:2] for line in text.stdout.splitlines()] == [
        ["ok", name] for name in names
    ]


@respx.mock(assert_all_called=False)
def test_doctor_command_unreachable_console_stops_at_tcp(
    runner: CliRunner, configured_env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(address: tuple[str, int], timeout: float) -> _Socket:
        raise ConnectionRefusedError("Connection refused")

    monkeypatch.setattr("xllama_remote.ui.doctor.socket.create_connection", refuse)
    health = respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(200, json=HEALTHY))
    r = runner.invoke(app, ["doctor", "--json"])
    # README: 1 = `doctor` failed (not 3: doctor reports, it does not raise).
    assert r.exit_code == 1, cli_output(r)
    checks = json.loads(r.stdout)
    assert [c["name"] for c in checks] == ["config", "sandbox", "web", "tcp"]
    assert not checks[-1]["ok"] and "Connection refused" in checks[-1]["detail"]
    assert not health.called
    text = runner.invoke(app, ["doctor"])
    assert text.exit_code == 1
    assert "FAIL tcp" in text.stdout and "hint: Is xllama in the foreground" in text.stdout


@respx.mock
def test_doctor_command_reports_a_failing_layer(
    runner: CliRunner, configured_env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "xllama_remote.ui.doctor.socket.create_connection", lambda a, timeout: _Socket()
    )
    respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(200, json=HEALTHY))
    respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json={"data": []}))
    r = runner.invoke(app, ["doctor", "--json"])
    assert r.exit_code == 1, cli_output(r)
    last = json.loads(r.stdout)[-1]
    assert last == {
        "name": "models",
        "ok": False,
        "detail": "no servable models",
        "hint": "Download one: xlr model pull lfm25-350m",
    }


@respx.mock
def test_plain_run_saves_the_answer_without_reasoning_and_a_cut_stream_saves_nothing(
    runner: CliRunner, configured_env: str
) -> None:
    """`xlr run -t none` takes the REPL's path: the reasoning is not part of
    the saved answer, and a stream that ends early saves nothing."""
    from tests.support.sse import _chunk, _sse
    from xllama_remote.harness.sessions import SessionStore

    answer = _completion("<think>hmm</think>Paris")
    respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=answer))
    first = runner.invoke(app, ["run", "-t", "none", "--save", "-o", "json", "capital?"])
    assert first.exit_code == 0, cli_output(first)
    assert json.loads(first.stdout)["final"] == "Paris"
    session = SessionStore().latest()
    assert session is not None
    saved = [m["content"] for m in session.messages if m["role"] == "assistant"]
    assert saved == ["Paris"]

    respx.post(CHAT_URL).mock(return_value=_sse(_chunk({"content": "half an"})))
    cut = runner.invoke(app, ["run", "-t", "none", "-c", "--stream", "and Spain?"])
    assert cut.exit_code != 0
    assert len(SessionStore().latest().messages) == len(session.messages)


@respx.mock
def test_train_status_says_why_a_job_failed_and_the_retention_readings(
    runner: CliRunner, configured_env: str
) -> None:
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    refused = {
        "state": "fail",
        "usable_samples": 12,
        "result": {
            "error": "retention: the trained model drifted from the base (2.1 > 1.5 nats/token)",
            "retention_loss_base": 0.9,
            "retention_loss_trained": 2.1,
        },
    }
    route = respx.get(f"{BASE_URL}/training/status")
    route.mock(return_value=httpx.Response(200, json=refused))
    shown = runner.invoke(app, ["train", "status"])
    assert shown.exit_code == 0, cli_output(shown)
    assert "error: retention: the trained model drifted" in shown.stdout
    assert "retention loss (nats/token): base 0.9 · trained 2.1" in shown.stdout
    # --json stays the server's body as is.
    assert json.loads(runner.invoke(app, ["train", "status", "--json"]).stdout) == refused

    # A job the gate did not check (both readings 0) and that succeeded: no extra lines.
    done = {
        "state": "done",
        "usable_samples": 12,
        "result": {"retention_loss_base": 0, "retention_loss_trained": 0},
    }
    route.mock(return_value=httpx.Response(200, json=done))
    plain = runner.invoke(app, ["train", "status"]).stdout
    assert "retention" not in plain and "error" not in plain


@respx.mock
def test_train_status_shows_what_the_last_run_trained_on(
    runner: CliRunner, configured_env: str
) -> None:
    """xllama ``result.dataset``: the hash of the samples the run read and its counts."""
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    dataset = {
        "sha256": "791d9daf2c6f49809a1cadf38b2b10875ccf5b557505fab5d7b37374bd2bcd53",
        "bytes": 443,
        "samples_read": 14,
        "skipped_dislike": 2,
        "skipped_origin": 1,
        "duplicates_dropped": 1,
        "refused_control_tokens": 0,
        "samples_used": 10,
        "tokens": 3412,
    }
    route = respx.get(f"{BASE_URL}/training/status")
    route.mock(
        return_value=httpx.Response(
            200, json={"state": "done", "usable_samples": 10, "result": {"dataset": dataset}}
        )
    )
    shown = runner.invoke(app, ["train", "status"])
    assert shown.exit_code == 0, cli_output(shown)
    assert (
        "dataset: sha256 791d9daf2c6f · 14 read · 10 used · 3412 tokens · skipped: "
        "2 dislike, 1 not from the pad, 1 duplicate, 0 control tokens"
    ) in shown.stdout

    # An older console, or a malformed block: no line, no error.
    for broken in ({}, {**dataset, "tokens": "many"}, {**dataset, "sha256": ""}):
        route.mock(
            return_value=httpx.Response(
                200, json={"state": "done", "usable_samples": 10, "result": {"dataset": broken}}
            )
        )
        plain = runner.invoke(app, ["train", "status"])
        assert plain.exit_code == 0, cli_output(plain)
        assert "dataset:" not in plain.stdout


@respx.mock
def test_train_status_shows_samples_by_origin_and_the_lan_switch(
    runner: CliRunner, configured_env: str
) -> None:
    """xllama #929: LAN samples train only when the console's Settings allow it."""
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    route = respx.get(f"{BASE_URL}/training/status")
    off = {
        "state": "ok",
        "usable_samples": 0,
        "samples": {"gui": 0, "lan": 9},
        "lan_samples_used": False,
        "outcome": "published",
        "outcome_message": "Your personalized model is ready.",
    }
    route.mock(return_value=httpx.Response(200, json=off))
    text = runner.invoke(app, ["train", "status"]).stdout
    assert "samples: 0 from the console · 9 from the LAN API" in text
    assert "not used for training" in text and "Also train on samples" in text
    assert "last run: Your personalized model is ready." in text

    on = {
        "state": "idle",
        "usable_samples": 9,
        "samples": {"gui": 0, "lan": 9},
        "lan_samples_used": True,
    }
    route.mock(return_value=httpx.Response(200, json=on))
    text = runner.invoke(app, ["train", "status"]).stdout
    assert "9 from the LAN API" in text and "not used for training" not in text

    # A console before #929: neither line.
    route.mock(return_value=httpx.Response(200, json={"state": "idle", "usable_samples": 3}))
    text = runner.invoke(app, ["train", "status"]).stdout
    assert "LAN API" not in text and "usable samples: 3" in text


@respx.mock
def test_train_status_names_the_published_trained_model(
    runner: CliRunner, configured_env: str
) -> None:
    """xllama #1072: ``model`` is the in-app model the last job published."""
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    route = respx.get(f"{BASE_URL}/training/status")
    body = {
        "state": "idle",
        "usable_samples": 12,
        "model": {
            "id": "personalized",
            "display": "Personalized (from your feedback)",
            "base": "lfm25-350m",
            "base_source": "catalogue",
            "created": "2026-12-01T21:00:00Z",
            "samples": 12,
        },
    }
    route.mock(return_value=httpx.Response(200, json=body))
    text = runner.invoke(app, ["train", "status"]).stdout
    assert (
        "model: personalized · trained from lfm25-350m (catalogue) · 12 samples · "
        "2026-12-01T21:00:00Z"
    ) in text
    assert json.loads(runner.invoke(app, ["train", "status", "--json"]).stdout) == body

    # A base the console cannot name: where it came from instead.
    unnamed = {**body, "model": {**body["model"], "base": None, "base_source": "custom"}}
    route.mock(return_value=httpx.Response(200, json=unnamed))
    text = runner.invoke(app, ["train", "status"]).stdout
    assert "model: personalized · base: custom · 12 samples" in text

    # A console before #1072 (or nothing published): no line.
    route.mock(return_value=httpx.Response(200, json={"state": "idle", "usable_samples": 3}))
    assert "model:" not in runner.invoke(app, ["train", "status"]).stdout


@respx.mock
def test_model_ls_and_show_say_a_model_was_trained_on_the_console(
    runner: CliRunner, configured_env: str
) -> None:
    """xllama #1072: origin and the trained model's base, in text and --json."""
    listed = [{"id": "lfm25-350m", "active": True, "origin": "catalogue"}, TRAINED_ENTRY]
    respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json={"data": listed}))
    rows = runner.invoke(app, ["model", "ls"]).stdout.splitlines()
    trained_row = next(line for line in rows if line.startswith("personalized"))
    assert "trained" in trained_row and "base lfm25-350m" in trained_row
    assert "Personalized (from your feedback)" in trained_row
    assert "trained" not in next(line for line in rows if line.startswith("lfm25-350m"))

    data = json.loads(runner.invoke(app, ["model", "ls", "--json"]).stdout)
    by_id = {d["id"]: d for d in data}
    assert by_id["lfm25-350m"]["origin"] == "catalogue" and by_id["lfm25-350m"]["trained"] is None
    assert by_id["personalized"]["origin"] == "trained"
    # A console that does not say whether it is an adapter (before xllama #1076).
    assert by_id["personalized"]["trained"] == {**TRAINED_ENTRY["trained"], "adapter": None}

    shown = runner.invoke(app, ["model", "show", "personalized"]).stdout
    for line in (
        "origin: trained on the console",
        "base: lfm25-350m (catalogue)",
        "method: partial_ft",
        "created: 2026-12-01T21:00:00Z",
        "samples: 12",
    ):
        assert line in shown, shown
    # What the server leaves out comes from the base's catalogue entry, and says so.
    assert "languages: en, ar" in shown and "[xllama (base lfm25-350m)]" in shown


@respx.mock
def test_model_show_on_a_console_that_does_not_say_the_origin(
    runner: CliRunner, configured_env: str
) -> None:
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    shown = runner.invoke(app, ["model", "show", "lfm25-350m"]).stdout
    assert "origin" not in shown and "base:" not in shown
    data = json.loads(runner.invoke(app, ["model", "show", "lfm25-350m", "--json"]).stdout)
    assert data["origin"] is None and data["trained"] is None


TRANSCRIBE_URL = f"{BASE_URL}/audio/transcriptions"
STT_MODELS = {
    "object": "list",
    "data": [
        {"id": "lfm25-350m", "active": True, "role": "chat"},
        {"id": "whisper-base-cpu-fp32", "role": "transcription"},
    ],
}


def _wav(tmp_path: Path, seconds: float) -> Path:
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes(b"\0\0" * int(16_000 * seconds)))
    return path


@respx.mock
def test_transcribe_picks_the_downloaded_speech_model_and_prints_the_text(
    runner: CliRunner, configured_env: str, tmp_path: Path
) -> None:
    caps = {**HEALTHY, "capabilities": {"transcriptions": True}}
    respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(200, json=caps))
    respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json=STT_MODELS))
    route = respx.post(TRANSCRIBE_URL).mock(
        return_value=httpx.Response(200, json={"text": " Che ore sono?"})
    )
    clip = _wav(tmp_path, 1.5)
    r = runner.invoke(app, ["transcribe", str(clip), "-l", "it"])
    assert r.exit_code == 0, cli_output(r)
    assert r.stdout == "Che ore sono?\n"
    sent = route.calls.last.request
    assert sent.headers["content-type"].startswith("multipart/form-data")
    for part in (b'name="model"\r\n\r\nwhisper-base-cpu-fp32', b'name="language"\r\n\r\nit'):
        assert part in sent.content
    assert b'filename="audio.wav"' in sent.content and clip.read_bytes() in sent.content
    piped = runner.invoke(app, ["transcribe", str(clip), "-m", "whisper-x", "--json"])
    assert piped.exit_code == 0, cli_output(piped)
    assert json.loads(piped.stdout) == {
        "text": "Che ore sono?",
        "model": "whisper-x",
        "seconds": 1.5,
    }


@respx.mock
def test_transcribe_says_why_before_uploading(
    runner: CliRunner, configured_env: str, tmp_path: Path
) -> None:
    health = respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={**HEALTHY, "capabilities": {"transcriptions": True}})
    )
    models = respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"object": "list", "data": STT_MODELS["data"][:1]})
    )
    route = respx.post(TRANSCRIBE_URL).mock(return_value=httpx.Response(200, json={"text": ""}))
    long_clip = runner.invoke(app, ["transcribe", str(_wav(tmp_path, 31))])
    assert long_clip.exit_code == 1 and "at most 30 s" in cli_output(long_clip)
    missing = runner.invoke(app, ["transcribe", str(tmp_path / "nope.wav")])
    assert missing.exit_code == 1 and "Cannot read" in cli_output(missing)
    no_model = runner.invoke(app, ["transcribe", str(_wav(tmp_path, 1))])
    assert no_model.exit_code == 1
    assert "xlr model pull whisper-base-cpu-fp32" in cli_output(no_model)
    health.mock(return_value=httpx.Response(200, json={**HEALTHY, "capabilities": {}}))
    refused = runner.invoke(app, ["transcribe", str(_wav(tmp_path, 1))])
    assert refused.exit_code == 2 and "'transcriptions' capability" in cli_output(refused)
    assert route.call_count == 0 and models.call_count == 1


@respx.mock
def test_model_ls_uses_live_catalogue_hints(runner: CliRunner, configured_env: str) -> None:
    respx.get(f"{ORIGIN}/health").respond(
        json={"service": "xllama", "capabilities": {"catalog": True}}
    )
    respx.get(f"{BASE_URL}/models").respond(json={"data": [{"id": "code", "active": True}]})
    respx.get(f"{ORIGIN}/api/catalog").respond(
        json={"data": [{"id": "code", "suggested_for": "coding"}, {"id": "missing"}]}
    )
    result = runner.invoke(app, ["model", "ls"])
    assert result.exit_code == 0
    assert "loaded · Coding" in result.stdout
    assert "missing" not in result.stdout
    rows = json.loads(runner.invoke(app, ["model", "ls", "--json"]).stdout)
    assert [row["suggestion"] for row in rows] == ["Coding"]

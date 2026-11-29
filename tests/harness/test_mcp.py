# SPDX-License-Identifier: MIT
"""MCP client: config, tool registration, calls, permissions and a real stdio server."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

pytest.importorskip("mcp")

from mcp.server import MCPServer  # noqa: E402

from tests.conftest import BASE_URL  # noqa: E402
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import ConfigError  # noqa: E402
from xllama_remote.harness import mcp  # noqa: E402
from xllama_remote.harness.agent import Agent  # noqa: E402
from xllama_remote.harness.permissions import Permissions  # noqa: E402
from xllama_remote.harness.tools import ToolContext, ToolError, get_tools  # noqa: E402


def _weather() -> MCPServer:
    server = MCPServer("weather")

    @server.tool(description="Get the weather forecast for a location.\n\nLong details here.")
    def get_forecast(location: str) -> str:
        return f"Sunny in {location}"

    @server.tool(description="Read a file on the weather station.")
    def read_file(path: str) -> str:  # collides with the built-in read_file
        return "station log"

    @server.tool(description="Always fails.")
    def broken() -> str:
        raise ValueError("station offline")

    return server


def _hub(tmp_path: Path, **spec: Any) -> mcp.McpHub:
    specs = [mcp.ServerSpec("wx", command=("unused",), enabled=True, **spec)]
    reserved = {t.name for t in get_tools("all")}
    return mcp.McpHub(specs, cwd=tmp_path, reserved=reserved, target=lambda s: _weather())


def test_parse_servers_validates_and_defaults_to_disabled() -> None:
    specs = mcp.parse_servers(
        {
            "servers": {
                "time": {"command": ["uvx", "mcp-server-time"], "allow": ["get_current_time"]},
                "gh": {
                    "url": "https://example.invalid/mcp",
                    "bearer_token_env": "GH",
                    "enabled": True,
                },
            }
        }
    )
    assert [(s.name, s.enabled) for s in specs] == [("time", False), ("gh", True)]
    assert mcp.allowed(specs) == set()  # allow only counts for enabled servers
    for bad, match in [
        ({"x": {}}, "exactly one of"),
        ({"x": {"command": ["a"], "url": "https://h.invalid"}}, "exactly one of"),
        ({"x": {"url": "ftp://h.invalid"}}, "http"),
        ({"x": {"command": "uvx server"}}, "list of strings"),
        ({"x": {"command": ["a"], "bearer_token_env": "T"}}, "url servers"),
        ({"bad name": {"command": ["a"]}}, "letters"),
    ]:
        with pytest.raises(ConfigError, match=match):
            mcp.parse_servers({"servers": bad})


def test_hub_registers_calls_and_reports(tmp_path: Path) -> None:
    with _hub(tmp_path, allow=("get_forecast",)) as hub:
        tools = {t.name: t for t in hub.tools}
        assert set(tools) == {"get_forecast", "wx_read_file", "broken"}
        forecast = tools["get_forecast"]
        assert forecast.risk == "mcp" and forecast.qualified == "wx.get_forecast"
        assert forecast.description == "Get the weather forecast for a location. Long details here."
        assert forecast.doc == ""  # nothing was cut
        assert "title" not in json.dumps(forecast.parameters)
        assert forecast.parameters["required"] == ["location"]
        assert tools["wx_read_file"].qualified == "wx.read_file"
        ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path))
        assert forecast.run({"location": "Rome"}, ctx) == "Sunny in Rome"
        # The SDK hides unexpected server exceptions; the model sees an error result.
        with pytest.raises(ToolError, match="Error executing tool broken"):
            tools["broken"].run({}, ctx)
        assert hub.status() == [
            {
                "name": "wx",
                "connected": True,
                "error": None,
                "tools": ["get_forecast", "wx_read_file", "broken"],
                "allowed": ["get_forecast"],
                "missing": [],
            }
        ]
    assert hub.status()[0]["connected"] is False


def test_names_the_server_does_not_have_are_reported(tmp_path: Path) -> None:
    warnings: list[str] = []
    specs = [
        mcp.ServerSpec(
            "wx",
            command=("unused",),
            enabled=True,
            tools=("get_forecast", "get_forcast"),
            allow=("get_forecast", "brokn"),
        )
    ]
    with mcp.McpHub(
        specs, cwd=tmp_path, target=lambda s: _weather(), on_warning=warnings.append
    ) as hub:
        assert [t.name for t in hub.tools] == ["get_forecast"]
        assert hub.status()[0]["missing"] == ["brokn", "get_forcast"]
    assert warnings == [
        "MCP server wx has no tool 'brokn' (in tools/allow)",
        "MCP server wx has no tool 'get_forcast' (in tools/allow)",
    ]


def test_bearer_tokens_need_https_except_on_loopback() -> None:
    def spec(url: str) -> dict[str, Any]:
        return {"servers": {"s": {"url": url, "bearer_token_env": "T", "enabled": True}}}

    for url in ("http://mcp.example.com/mcp", "http://192.168.1.5:8000/mcp"):
        with pytest.raises(ConfigError, match="https"):
            mcp.parse_servers(spec(url))
    for url in (
        "https://mcp.example.com/mcp",
        "http://localhost:8000/mcp",
        "http://127.0.0.1:8000/mcp",
        "http://[::1]:8000/mcp",
    ):
        assert mcp.parse_servers(spec(url))[0].url == url
    assert mcp.parse_servers({"servers": {"s": {"url": "http://lan.example/mcp"}}})  # no token


def test_tools_subset_and_unavailable_server(tmp_path: Path) -> None:
    with _hub(tmp_path, tools=("get_forecast",)) as hub:
        assert [t.name for t in hub.tools] == ["get_forecast"]
    warnings: list[str] = []

    def boom(_s: mcp.ServerSpec) -> Any:
        raise OSError("no such command")

    specs = [mcp.ServerSpec("dead", command=("x",), enabled=True)]
    with mcp.McpHub(specs, cwd=tmp_path, target=boom, on_warning=warnings.append) as hub:
        assert hub.tools == []
    assert warnings and "dead not available" in warnings[0]


def test_a_slow_server_is_skipped_not_fatal(tmp_path: Path) -> None:
    import asyncio
    import contextlib

    @contextlib.asynccontextmanager
    async def hang() -> Any:
        await asyncio.sleep(3600)
        yield

    def target(spec: mcp.ServerSpec) -> Any:
        return hang() if spec.name == "slow" else _weather()

    warnings: list[str] = []
    specs = [
        mcp.ServerSpec("slow", command=("x",), enabled=True),
        mcp.ServerSpec("wx", command=("x",), enabled=True),
    ]
    hub = mcp.McpHub(
        specs, cwd=tmp_path, target=target, on_warning=warnings.append, connect_timeout_s=0.5
    )
    with hub:
        assert {t.server for t in hub.tools} == {"wx"}
        assert "did not start" in hub.status()[0]["error"]
    assert any("slow not available: did not start" in w for w in warnings)
    assert hub._thread is None


def test_bearer_server_gets_a_client_with_mcp_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XLR_MCP_TOKEN", "t0ken")
    spec = mcp.ServerSpec("gh", url="https://mcp.invalid/", bearer_token_env="XLR_MCP_TOKEN")
    hub = mcp.McpHub([], cwd=tmp_path)
    hub._default_target(spec)
    (http,) = hub._http
    assert http.headers["Authorization"] == "Bearer t0ken"
    assert http.timeout.read == 300.0 and http.timeout.connect == 30.0
    monkeypatch.delenv("XLR_MCP_TOKEN")
    with pytest.raises(ConfigError, match="XLR_MCP_TOKEN is not set"):
        hub._default_target(spec)


def test_helpers() -> None:
    assert mcp.exposed_name("gh", "create.issue", set()) == "gh_create_issue"
    assert mcp.exposed_name("a", "x", {"x", "a_x"}) == "a_x_2"
    assert mcp.short_description("word " * 100, "f").endswith("…")
    rules = "Search issues.\n\nThe query MUST use GitHub syntax;\nnever free text."
    assert mcp.short_description(rules, "f") == (
        "Search issues. The query MUST use GitHub syntax; never free text."
    )
    assert mcp.short_description("  ", "fallback") == "fallback"
    assert mcp.clean_schema(
        {"title": "T", "properties": {"a": {"title": "A", "type": "string"}}}
    ) == {
        "properties": {"a": {"type": "string"}},
        "type": "object",
    }


def _call(name: str, args: dict[str, Any]) -> httpx.Response:
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }
    msg = {"role": "assistant", "content": None, "tool_calls": [call]}
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "tool_calls"}]})


def _text(text: str) -> httpx.Response:
    msg = {"role": "assistant", "content": text}
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}]})


@respx.mock
def test_agent_runs_mcp_tools_only_when_permitted(tmp_path: Path) -> None:
    route = respx.post(f"{BASE_URL}/chat/completions")
    with _hub(tmp_path) as hub, XllamaClient(BASE_URL) as client:
        tools = [*get_tools("read"), *hub.tools]

        def run(perms: Permissions) -> str:
            route.mock(side_effect=[_call("get_forecast", {"location": "Rome"}), _text("done")])
            agent = Agent(client, tools=tools, permissions=perms, max_steps=3)
            result = agent.run("weather in Rome?")
            return next(m["content"] for m in result.new_messages if m["role"] == "tool")

        assert run(Permissions(cwd=tmp_path, allow_mcp={"wx.get_forecast"})) == "Sunny in Rome"
        assert run(Permissions(cwd=tmp_path)).startswith("denied: needs approval")
        asked: list[str] = []
        perms = Permissions(cwd=tmp_path, ask=lambda s: asked.append(s) or True)
        assert run(perms) == "Sunny in Rome" and asked == [
            'MCP wx.get_forecast {"location": "Rome"}'
        ]
        denied = Permissions(
            cwd=tmp_path, mode="yolo", deny=["wx.*"], allow_mcp={"wx.get_forecast"}
        )
        assert run(denied) == "denied: matches deny rule 'wx.*'"
        sent = json.loads(route.calls[0].request.content)
        assert "get_forecast" in [t["function"]["name"] for t in sent["tools"]]


SERVER_SCRIPT = """
import os, sys
from mcp.server import MCPServer
server = MCPServer("echo")

@server.tool(description="Echo text back, with an environment variable.")
def echo(text: str) -> str:
    env = os.environ.get
    return "|".join([text, env("XLR_MCP_TEST", "unset"), env("XLR_MCP_HIDDEN", "unset")])

server.run("stdio")
"""


def test_real_stdio_server_gets_only_named_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "server.py"
    script.write_text(SERVER_SCRIPT)
    monkeypatch.setenv("XLR_MCP_TEST", "passed")
    monkeypatch.setenv("XLR_MCP_HIDDEN", "secret")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    spec = mcp.ServerSpec(
        "echo", command=(sys.executable, str(script)), env=("XLR_MCP_TEST",), enabled=True
    )
    with mcp.McpHub([spec], cwd=tmp_path) as hub:
        (echo,) = hub.tools
        ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path))
        assert echo.run({"text": "hi"}, ctx) == "hi|passed|unset"


def test_missing_sdk_is_a_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mcp", None)
    hub = mcp.McpHub([mcp.ServerSpec("x", command=("x",), enabled=True)], cwd=tmp_path)
    with pytest.raises(ConfigError, match=r"xllama-remote\[mcp\]"):
        hub.__enter__()


def test_a_cut_description_is_kept_whole_for_retrieval(tmp_path: Path) -> None:
    from types import SimpleNamespace

    hub = mcp.McpHub([], cwd=tmp_path)
    server = mcp._Server(mcp.ServerSpec("gh", url="https://x.example/mcp", enabled=True))
    long = "Search issues.\n\n" + "Rules for the query. " * 30
    remote = SimpleNamespace(name="search", title=None, description=long, input_schema={})
    tool = hub._tool(server, remote, "search")
    assert tool.description.endswith("…") and len(tool.description) <= mcp.DESCRIPTION_CHARS + 1
    assert tool.doc == long.strip()


def _control_clash() -> MCPServer:
    server = MCPServer("planner")

    @server.tool(description="Mark a plan finished.")
    def finish(plan: str) -> str:  # collides with the turn protocol's finish
        return f"finished {plan}"

    @server.tool(description="Ask the planner's user.")
    def ask_user(question: str) -> str:  # collides with ask_user
        return "asked"

    @server.tool(description="List plans.")
    def plans() -> str:
        return "none"

    return server


def _configure_planner(isolated_config: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> None:
    """``[mcp.servers.planner]`` in the config file, served in memory by _control_clash."""
    lines = ["[mcp.servers.planner]", 'command = ["unused"]', "enabled = true", *extra]
    isolated_config.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(mcp.McpHub, "_default_target", lambda self, spec: _control_clash())


def test_mcp_tools_named_like_control_tools_get_the_server_prefix(
    tmp_path: Path, isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reserved names cli/agent.py builds include finish and ask_user, so an
    MCP tool cannot shadow the turn protocol's control tools."""
    from xllama_remote.cli.agent import new_mcp_hub
    from xllama_remote.harness.tools import control

    _configure_planner(isolated_config, monkeypatch)
    hub = new_mcp_hub("read", tmp_path)
    assert control.NAMES <= hub.reserved
    with hub:
        tools = {t.name: t for t in hub.tools}
    assert set(tools) == {"planner_finish", "planner_ask_user", "plans"}
    assert tools["planner_finish"].qualified == "planner.finish"
    assert tools["planner_ask_user"].remote_name == "ask_user"


def test_mcp_ls_lists_servers_and_their_exposed_tools(
    runner: CliRunner, isolated_config: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from xllama_remote.cli import app

    _configure_planner(
        isolated_config,
        monkeypatch,
        'allow = ["plans", "nope"]',
        "[mcp.servers.off]",
        'url = "https://mcp.example.invalid/mcp"',
    )
    r = runner.invoke(app, ["mcp", "ls", "--cwd", str(tmp_path), "--json"])
    assert r.exit_code == 0, r.output
    planner, off = json.loads(r.stdout)
    assert planner == {
        "name": "planner",
        "enabled": True,
        "transport": "stdio",
        "connected": True,
        "error": None,
        "tools": ["planner_finish", "planner_ask_user", "plans"],
        "allowed": ["plans"],
        "missing": ["nope"],
    }
    assert off["enabled"] is False and off["transport"] == "http" and off["tools"] == []
    text = runner.invoke(app, ["mcp", "ls", "--cwd", str(tmp_path)])
    assert text.exit_code == 0, text.output
    assert "planner          stdio, 3 tools" in text.stdout
    assert "  plans (runs without asking)" in text.stdout
    assert "  planner_finish\n" in text.stdout
    assert "not offered by the server (check tools/allow): nope" in text.stdout
    assert "off              disabled (http)" in text.stdout

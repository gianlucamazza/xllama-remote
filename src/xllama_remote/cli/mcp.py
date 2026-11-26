# SPDX-License-Identifier: MIT
"""``xlr mcp ls``: configured MCP servers and the tools they offer."""

from __future__ import annotations

from pathlib import Path

import typer

from xllama_remote.api.errors import XlrError
from xllama_remote.cli.agent import mcp_hub, mcp_servers
from xllama_remote.cli.state import CwdOpt, JsonOpt, fail
from xllama_remote.ui import output

mcp_app = typer.Typer(help="MCP servers (tools from other programs).", no_args_is_help=True)


def register(app: typer.Typer) -> None:
    app.add_typer(mcp_app, name="mcp")


@mcp_app.command("ls")
def ls_cmd(cwd: CwdOpt = Path("."), as_json: JsonOpt = False) -> None:
    """Connect to the enabled servers and list their tools (disabled ones are shown)."""
    try:
        specs = mcp_servers()
    except XlrError as exc:
        fail(exc)
    with mcp_hub("read", cwd) as hub:
        live = {s["name"]: s for s in hub.status()}
    rows = []
    for spec in specs:
        state = live.get(spec.name)
        rows.append(
            {
                "name": spec.name,
                "enabled": spec.enabled,
                "transport": "http" if spec.url else "stdio",
                "connected": bool(state and state["connected"]),
                "error": state["error"] if state else None,
                "tools": state["tools"] if state else [],
                "allowed": state["allowed"] if state else [],
                "missing": state["missing"] if state else [],
            }
        )
    if as_json:
        output.emit_json(rows)
        return
    con = output.out()
    if not rows:
        con.print("No MCP servers configured ([mcp.servers.<name>] in config.toml).", markup=False)
    for row in rows:
        if not row["enabled"]:
            con.print(f"{row['name']:16} disabled ({row['transport']})", markup=False)
            continue
        if row["error"]:
            con.print(f"{row['name']:16} error: {row['error']}", markup=False)
            continue
        con.print(f"{row['name']:16} {row['transport']}, {len(row['tools'])} tools", markup=False)
        for tool in row["tools"]:
            mark = " (runs without asking)" if tool in row["allowed"] else ""
            con.print(f"  {tool}{mark}", markup=False)
        if row["missing"]:
            names = ", ".join(row["missing"])
            con.print(f"  not offered by the server (check tools/allow): {names}", markup=False)

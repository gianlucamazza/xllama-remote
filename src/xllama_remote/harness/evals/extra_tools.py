# SPDX-License-Identifier: MIT
"""Tools from outside the built-in profiles, for measuring tool retrieval.

Names, descriptions and parameters follow widely used MCP servers (the
reference ``fetch``, ``git``, ``time``, ``memory`` and ``sqlite`` servers,
GitHub, Slack, Google Calendar, Gmail, a weather server, Playwright), so the
eval sees the kind of set an MCP-enabled profile produces. They never run:
the eval stops after the model's first call and records it.
"""

from __future__ import annotations

from typing import Any

from xllama_remote.harness.tools import Tool, ToolContext

STUB = "(eval stub: not executed)"


def _stub(_args: dict[str, Any], _ctx: ToolContext) -> str:
    return STUB


def _tool(name: str, description: str, required: list[str], **props: str) -> Tool:
    schema = {
        "type": "object",
        "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
        "required": required,
    }
    return Tool(name, description, schema, "read", _stub)


EXTRA: list[Tool] = [
    _tool(
        "fetch",
        "Fetches a URL from the internet and extracts its contents as markdown.",
        ["url"],
        url="URL to fetch",
    ),
    _tool(
        "git_log",
        "Shows the commit logs of a git repository.",
        ["repo_path"],
        repo_path="path to the git repository",
        max_count="maximum number of commits to show",
    ),
    _tool(
        "convert_time",
        "Convert time between timezones.",
        ["source_timezone", "time", "target_timezone"],
        source_timezone="source IANA timezone name, e.g. Europe/Rome",
        time="time to convert in 24-hour format (HH:MM)",
        target_timezone="target IANA timezone name, e.g. Asia/Tokyo",
    ),
    _tool(
        "create_entities",
        "Create multiple new entities in the knowledge graph memory.",
        ["entities"],
        entities="entities to remember, as JSON",
    ),
    _tool(
        "read_query",
        "Execute a SELECT query on the SQLite database.",
        ["query"],
        query="SELECT SQL query to execute",
    ),
    _tool(
        "create_issue",
        "Create a new issue in a GitHub repository.",
        ["owner", "repo", "title"],
        owner="repository owner",
        repo="repository name",
        title="issue title",
        body="issue body",
    ),
    _tool(
        "search_issues",
        "Search for issues and pull requests across GitHub repositories.",
        ["q"],
        q="search query using GitHub issues search syntax",
    ),
    _tool(
        "slack_post_message",
        "Post a new message to a Slack channel.",
        ["channel_id", "text"],
        channel_id="the ID of the channel to post to",
        text="the message text to post",
    ),
    _tool(
        "list_events",
        "List events from the user's Google Calendar in a time range.",
        [],
        time_min="start of the range, ISO 8601",
        time_max="end of the range, ISO 8601",
    ),
    _tool(
        "send_email",
        "Send an email message with Gmail.",
        ["to", "subject", "body"],
        to="recipient email address",
        subject="email subject",
        body="email body",
    ),
    _tool(
        "get_forecast",
        "Get the weather forecast for a location.",
        ["location"],
        location="city name, e.g. Rome",
    ),
    _tool(
        "browser_navigate",
        "Navigate the browser to a URL.",
        ["url"],
        url="the URL to navigate to",
    ),
]

# SPDX-License-Identifier: MIT
"""The turn protocol's control tools (ADR 0003, points 1-6).

Under the protocol a task ends only through one of these: ``finish`` gives
the final answer, ``ask_user`` a question back to the user. They act on
nothing, so the agent handles them itself (no permissions, no hooks) and
never runs them as tools; a run that ends on one stores the answer or the
question as plain assistant text (point 4), so nothing downstream sees them.
"""

from __future__ import annotations

from typing import Any, Literal

from xllama_remote.harness.tools.registry import Tool, ToolContext

FINISH = "finish"
ASK_USER = "ask_user"
NAMES = frozenset({FINISH, ASK_USER})
Control = Literal["finish", "ask_user"]


def _never(_args: dict[str, Any], _ctx: ToolContext) -> str:
    raise RuntimeError("control tools are handled by the agent, never run")


def _text_argument(name: str, description: str) -> dict[str, Any]:
    # Strict: the argument is required, non-empty and alone, so a server that
    # builds its grammar from the schema (llama.cpp) can only produce a call
    # that carries it. Tool.validate checks the same for servers that do not.
    return {
        "type": "object",
        "properties": {name: {"type": "string", "minLength": 1, "description": description}},
        "required": [name],
        "additionalProperties": False,
    }


FINISH_TOOL = Tool(
    name=FINISH,
    description="End the task with your final answer to the user. Call it alone.",
    parameters=_text_argument("answer", "The complete final answer, in the user's language."),
    risk="read",
    run=_never,
)
ASK_USER_TOOL = Tool(
    name=ASK_USER,
    description=(
        "Ask the user a question when you need information only they have. Call it alone."
    ),
    parameters=_text_argument("question", "The question, in the user's language."),
    risk="read",
    run=_never,
)
TOOLS: tuple[Tool, ...] = (FINISH_TOOL, ASK_USER_TOOL)
ARGUMENT: dict[str, str] = {FINISH: "answer", ASK_USER: "question"}

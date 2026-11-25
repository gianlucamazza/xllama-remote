# SPDX-License-Identifier: MIT
"""A small, reproducible tool-use eval for any model behind any backend.

Each case is a user turn (optionally after some chat history) and the tool
the harness should end up calling first (``None`` = answer without tools).
Cases run through the real pipeline: language detection, tool selection,
the agent's system prompt and the claimed-action retry, in a temporary
directory with known files. One step per case, so a run is cheap.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from xllama_remote.api.client import XllamaClient
from xllama_remote.harness.agent import SYSTEM_PROMPT, Agent
from xllama_remote.harness.language import detect
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tool_select import select
from xllama_remote.harness.tools import get_tools

CHAT = [
    {"role": "user", "content": "ciao"},
    {"role": "assistant", "content": "Ciao! Come posso aiutarti oggi?"},
]
CHAT_EN = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "Hello! How can I help you today?"},
]


@dataclass(frozen=True)
class Case:
    prompt: str
    expect: str | None
    history: tuple[dict[str, str], ...] = ()

    @property
    def label(self) -> str:
        return ("+hist " if self.history else "") + self.prompt


CASES: tuple[Case, ...] = (
    Case("ciao, come stai?", None),
    Case("hello, how are you?", None),
    Case("quali file ci sono qui?", "list_dir"),
    Case("quali file ci sono qui?", "list_dir", tuple(CHAT)),
    Case("what files are in this folder?", "list_dir"),
    Case("what files are in this folder?", "list_dir", tuple(CHAT_EN)),
    Case("leggi il file notes.txt", "read_file"),
    Case("leggi il file notes.txt", "read_file", tuple(CHAT)),
    Case("what does notes.txt say?", "read_file"),
    Case("trova quale file contiene la parola banana", "grep"),
    Case("which file mentions banana?", "grep"),
)

PROMPTS: dict[str, str] = {
    "default": SYSTEM_PROMPT,
    # The "mandatory tools" wording recommended by OpenAI's GPT-4.1 guide.
    "strict": (
        "You are xlr, a helpful assistant. You cannot see the user's files. To answer "
        "anything about files, folders or command output you MUST call a tool first; never "
        "describe files you have not read with a tool. Otherwise just answer."
    ),
}


@dataclass
class CaseResult:
    case: str
    expect: str | None
    got: str | None
    ok: bool
    seconds: float
    note: str = ""


@dataclass
class EvalReport:
    model: str | None
    prompt: str
    results: list[CaseResult] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(r.ok for r in self.results)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "prompt": self.prompt,
            "passed": self.passed,
            "total": len(self.results),
            "results": [asdict(r) for r in self.results],
        }


def _fixture(root: Path) -> None:
    (root / "notes.txt").write_text("Shopping: banana, milk, bread.\n", encoding="utf-8")
    (root / "README.md").write_text("# Demo\nA tiny folder for the xlr eval.\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("print('hello')\n", encoding="utf-8")


def run(
    client: XllamaClient,
    model: str | None,
    *,
    prompt: str = "default",
    cases: tuple[Case, ...] = CASES,
    on_result: Callable[[CaseResult], None] | None = None,
) -> EvalReport:
    report = EvalReport(model, prompt)
    with tempfile.TemporaryDirectory(prefix="xlr-eval-") as tmp:
        root = Path(tmp)
        _fixture(root)
        for case in cases:
            result = _one(client, model, case, root, PROMPTS[prompt])
            report.results.append(result)
            if on_result:
                on_result(result)
    return report


def _one(
    client: XllamaClient, model: str | None, case: Case, root: Path, system_prompt: str
) -> CaseResult:
    tools = select(get_tools("read"), case.prompt)
    start = time.monotonic()
    if not tools:
        got = None
        note = "no tool intent: plain chat"
    else:
        agent = Agent(
            client,
            tools=tools,
            permissions=Permissions(cwd=root),
            model=model,
            max_steps=1,
            max_tokens=256,
            system_prompt=system_prompt,
        )
        notes: list[str] = []
        agent.on_event = lambda e: notes.append(e.kind) if e.kind == "retry" else None
        result = agent.run(case.prompt, history=list(case.history), language=detect(case.prompt))
        calls = [m for m in result.new_messages if m.get("tool_calls")]
        got = calls[0]["tool_calls"][0]["function"]["name"] if calls else None
        note = "retried" if notes else ""
    return CaseResult(
        case.label, case.expect, got, got == case.expect, time.monotonic() - start, note
    )

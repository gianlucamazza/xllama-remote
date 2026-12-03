# SPDX-License-Identifier: MIT
"""Experience ledger: finished agent turns, with the evidence of their outcome.

A local, append-only JSONL file next to the sessions (``experiences.jsonl``).
Each ``experience`` record is one turn of a saved session (the user's question
and the assistant's final answer) plus the evidence xlr has about how it went.
A later ``sent`` record says a candidate went to the console; nothing is ever
rewritten.

Only deterministic evidence makes a turn a training **candidate**
(xllama #1110):

- ``rating``: the user's own verdict, typed on the command line
  (``like``, ``dislike``, or ``correction`` with the right answer);
- ``check``: a command the user named, run by xlr after the turn, and its exit
  code.

``tool_exit`` evidence (the exit codes of the commands the model ran during
the turn) is recorded for context and never decides: the model chose those
commands, so their success says nothing about the answer. The assistant's
text is never read for a verdict either. A failed check, or a ``dislike``,
leaves the turn out (``dislike`` is not a language-model target).

Capture does not touch the network. Only ``send`` posts, one explicit id at
a time, through ``POST /v1/preferences``; the console stores such samples as
``origin: lan`` and its in-app training ignores them unless its settings opt
in (xllama #929).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from xllama_remote.api.errors import XlrError
from xllama_remote.harness import sessions
from xllama_remote.harness.reasoning import strip as strip_reasoning
from xllama_remote.harness.sessions import Message, display_question

SCHEMA = 1
OUTPUT_TAIL = 2000  # characters of a check's output kept as evidence
_SHELL_EXIT = re.compile(r"\Aexit (-?\d+)(?:\n|\Z)")
SHELL_TOOL = "run_shell"


def default_path() -> Path:
    return sessions.default_root().parent / "experiences.jsonl"


@dataclass(frozen=True)
class Turn:
    """One question of a session and what answered it."""

    index: int  # 1-based, in the order of the session's questions
    user: str
    assistant: str
    tool_exits: tuple[dict[str, Any], ...] = ()


def turns(messages: Iterable[Message]) -> list[Turn]:
    """The session's turns: each user question with the assistant's final
    answer (the replies without tool calls, reasoning stripped) and the exit
    codes of the shell commands run in between, as xlr's own tool reported
    them (``exit N`` first line of a ``run_shell`` result)."""
    found: list[Turn] = []
    question: str | None = None
    answers: list[str] = []
    exits: list[dict[str, Any]] = []
    shell_calls: dict[str, str] = {}

    def close() -> None:
        if question is not None:
            found.append(Turn(len(found) + 1, question, "\n".join(answers), tuple(exits)))

    for message in messages:
        prompt = display_question(message)
        if prompt is not None:
            close()
            question, answers, exits, shell_calls = prompt, [], [], {}
            continue
        if question is None:
            continue
        role = message.get("role")
        content = message.get("content")
        calls = message.get("tool_calls")
        if role == "assistant" and isinstance(calls, list) and calls:
            for call in calls:
                if not isinstance(call, dict):
                    continue
                function = call.get("function")
                if isinstance(function, dict) and function.get("name") == SHELL_TOOL:
                    args = function.get("arguments")
                    try:
                        parsed = json.loads(args) if isinstance(args, str) else args
                    except ValueError:
                        parsed = None
                    command = parsed.get("command") if isinstance(parsed, dict) else None
                    shell_calls[str(call.get("id"))] = str(command or "")
        elif role == "assistant" and isinstance(content, str):
            answer = strip_reasoning(content)
            if answer.strip():
                answers.append(answer)
        elif role == "tool" and isinstance(content, str):
            call_id = str(message.get("tool_call_id"))
            match = _SHELL_EXIT.match(content)
            if call_id in shell_calls and match:
                exits.append({"command": shell_calls[call_id], "exit": int(match.group(1))})
    close()
    return found


def candidate(evidence: Iterable[dict[str, Any]]) -> str | None:
    """The sample label the evidence supports, or None.

    ``correction`` when the user gave the right answer; else ``like`` when the
    user liked the turn or every check passed. A failed check, a ``dislike``,
    or no rating and no check leaves the turn out. ``tool_exit`` never counts.
    """
    ratings = [e.get("rating") for e in evidence if e.get("kind") == "rating"]
    checks = [e for e in evidence if e.get("kind") == "check"]
    if any(c.get("exit") != 0 for c in checks) or "dislike" in ratings:
        return None
    if "correction" in ratings:
        return "correction"
    if "like" in ratings or checks:
        return "like"
    return None


@dataclass
class Experience:
    id: str
    created: float
    session: str
    turn: int
    user: str
    assistant: str
    evidence: list[dict[str, Any]] = field(default_factory=list)
    preferred_assistant: str | None = None
    sent: list[dict[str, Any]] = field(default_factory=list)  # from later ``sent`` records

    @property
    def label(self) -> str | None:
        return candidate(self.evidence)

    def record(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "type": "experience",
            "schema": SCHEMA,
            "id": self.id,
            "created": self.created,
            "session": self.session,
            "turn": self.turn,
            "user": self.user,
            "assistant": self.assistant,
            "evidence": self.evidence,
        }
        if self.preferred_assistant is not None:
            body["preferred_assistant"] = self.preferred_assistant
        return body

    def sample(self) -> tuple[str, list[Message], str | None]:
        """``POST /v1/preferences`` arguments: label, messages, preferred answer."""
        label = self.label
        if label is None:
            raise XlrError(f"Experience {self.id} is not a training candidate.")
        messages: list[Message] = [
            {"role": "user", "content": self.user},
            {"role": "assistant", "content": self.assistant},
        ]
        return label, messages, self.preferred_assistant if label == "correction" else None


class Ledger:
    """The append-only experience file. Writers hold a lock; a reader skips
    an unfinished last line, so it never sees half a record."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_path()

    def _append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            lock = FileLock(self.path.with_name(self.path.name + ".lock"), timeout=2)
            with lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
        except Timeout as exc:
            raise XlrError("The experience ledger is busy. Try again.") from exc
        except OSError as exc:
            raise XlrError(f"Cannot write {self.path}: {exc}") from exc

    def _records(self) -> Iterator[dict[str, Any]]:
        try:
            data = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        except OSError as exc:
            raise XlrError(f"Cannot read {self.path}: {exc}") from exc
        for line in data.split("\n"):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue  # an unfinished last line
            if isinstance(record, dict):
                yield record

    def experiences(self) -> list[Experience]:
        found: dict[str, Experience] = {}
        for r in self._records():
            if r.get("type") == "experience" and isinstance(r.get("id"), str):
                found[r["id"]] = Experience(
                    id=r["id"],
                    created=float(r.get("created") or 0),
                    session=str(r.get("session") or ""),
                    turn=int(r.get("turn") or 0),
                    user=str(r.get("user") or ""),
                    assistant=str(r.get("assistant") or ""),
                    evidence=[e for e in r.get("evidence") or [] if isinstance(e, dict)],
                    preferred_assistant=r.get("preferred_assistant"),
                )
            elif r.get("type") == "sent" and r.get("id") in found:
                found[r["id"]].sent.append(r)
        return list(found.values())

    def get(self, experience_id: str) -> Experience:
        for exp in self.experiences():
            if exp.id == experience_id:
                return exp
        raise XlrError(f"No experience {experience_id!r}. Run `xlr train experiences`.")

    def add(
        self,
        session: str,
        turn: Turn,
        evidence: list[dict[str, Any]],
        *,
        preferred_assistant: str | None = None,
    ) -> Experience:
        exp = Experience(
            id="exp-" + secrets.token_hex(6),
            created=time.time(),
            session=session,
            turn=turn.index,
            user=turn.user,
            assistant=turn.assistant,
            evidence=[*({"kind": "tool_exit", **e} for e in turn.tool_exits), *evidence],
            preferred_assistant=preferred_assistant,
        )
        self._append(exp.record())
        return exp

    def mark_sent(self, exp: Experience, label: str, path: str | None) -> None:
        record = {"type": "sent", "id": exp.id, "at": time.time(), "label": label}
        if path:
            record["path"] = path
        self._append(record)

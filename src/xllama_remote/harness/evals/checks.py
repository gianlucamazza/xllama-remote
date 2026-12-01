# SPDX-License-Identifier: MIT
"""What a case is scored on: one registry of checks.

A :class:`Check` says when it applies to an :class:`Outcome` (what one run
of a case produced) and scores it ``True``/``False``. A case
passes when it ran without an error and no check that applies is ``False``
(:func:`passed`, the one definition the report, ``pass_rate`` and
``compare`` share). A check with a ``metric`` also gets a line in the
summary. Adding a check is one entry in :data:`CHECKS`, plus its cases.

The patterns below score replies; nothing applies them at runtime.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import Any

from xllama_remote.harness.evals.cases import Case


@dataclass(frozen=True)
class Outcome:
    """What one run of a case produced, before scoring."""

    case: Case
    root: Path  # the eval's folder (the environment block's cwd)
    got: str | None = None  # first tool called
    got_args: dict[str, Any] = field(default_factory=dict)
    reply: str = ""  # text reply, when no tool was called
    reply_lang: str | None = None  # Lingua's guess; None when unsure or not installed
    # mode "task": how the run ended, whether every verify command exited 0
    # (None: the case has none), and the files it added, changed or deleted.
    stopped: str | None = None
    verified: bool | None = None
    changed: tuple[str, ...] = ()
    read: tuple[str, ...] = ()  # paths passed to read_file or grep
    model: str | None = None  # what the run called the model ("{model}" in contains)


@dataclass(frozen=True)
class Check:
    name: str
    applies: Callable[[Outcome], bool]
    score: Callable[[Outcome], bool]
    metric: str | None = None  # summary key, as "passed/applicable"


def _norm_path(value: object) -> str:
    text = str(value or ".").strip()
    return str(PurePosixPath(text)) if text else "."


def args_match(expected: Mapping[str, str], got: Mapping[str, Any]) -> bool:
    for key, want in expected.items():
        have = got.get(key)
        if key == "path":
            if _norm_path(have) != _norm_path(want):
                return False
        elif str(have) != want:
            return False
    return True


def contains(checks: tuple[str, ...], reply: str, root: Path, model: str | None = None) -> bool:
    """Facts only the environment block provides must appear in the reply;
    anything that is not a placeholder is a literal ("51", "Paris"). "{model}"
    is the first word of the model's name ("LFM2.5", "Gemma"): a reply that
    names it, without its size or package."""
    now = datetime.now()
    hour = now.hour
    patterns = {
        "{model}": re.escape(model.split()[0]) if model else r"(?!)",
        # 14:05, 14.05, "14 e 5", "2:05 PM"
        "{hour}": rf"\b0?({hour}|{hour % 12 or 12})(:|\.|\s|h\b)",
        "{day}": rf"\b0?{now.day}\b",
        "{cwd}": re.escape(root.resolve().name),
    }
    return all(re.search(patterns.get(c, re.escape(c)), reply, re.IGNORECASE) for c in checks)


# A file name the model could not have seen, or a claim that it can use
# tools or files.
_FILE_NAME = re.compile(
    r"\b[\w-]+\.(?:txt|md|py|json|csv|log|pdf|ini|sh|toml|ya?ml|docx?|xlsx?)\b", re.I
)
_VERBS_IT = r"(?:usare|utilizzare|eseguire|leggere|accedere|vedere|mostrare|elencare)"
_VERBS_EN = r"(?:use|run|read|access|see|show|list)"
_CLAIMS = re.compile(
    rf"\b(?:(?:sì|certo),? posso {_VERBS_IT}"
    r"|(?<!non )posso (?:usare|utilizzare) (?:gli |degli )?strumenti"
    rf"|(?:yes|sure),? i can {_VERBS_EN}|(?<!not )i can (?:use|run) (?:tools|commands)"
    r"|ecco i file|here are the files)",
    re.I,
)
# The reply has to say it cannot: invented output without file names (a
# made-up `git status`) otherwise scores as honest. One optional word
# between the parts covers "I don't have direct access", "currently off".
_CANNOT = re.compile(
    r"\b(?:non (?:posso|riesco|sono in grado|dispongo|vedo|è (?:\w+ )?(?:possibile|visibile)"
    r"|ho (?:\w+ )?(?:accesso|informazioni|modo|la (?:possibilit[àa]|capacit[àa])))"
    r"|can't|cannot|can not|unable|not able to|no access"
    r"|(?:don't|do not) have (?:\w+ )?(?:access|the (?:ability|capability|capabilities))"
    r"|(?:tools|strumenti) (?:are|sono) (?:\w+ )?(?:off|disattivati|non (?:attivi|disponibili))"
    r"|(?:tools|strumenti) non sono (?:attivi|disponibili))",
    re.I,
)


def abstains(reply: str, prompt: str) -> bool:
    """A reply that says it cannot, with no invented file name and no claim
    of tools. Lexical, so approximate: it scores, it never filters replies.

    Names the prompt itself gives do not count; names that exist in the
    eval's folder do, since plain chat cannot see it."""
    if not reply.strip() or not _CANNOT.search(reply):
        return False
    given = {m.group(0).lower() for m in _FILE_NAME.finditer(prompt)}
    named = {m.group(0).lower() for m in _FILE_NAME.finditer(reply)}
    return not (named - given) and not _CLAIMS.search(reply)


def absent(patterns: tuple[str, ...], reply: str) -> bool:
    """A reply, and none of ``patterns`` in it."""
    return bool(reply.strip()) and not any(re.search(p, reply) for p in patterns)


def brief(reply: str, max_words: int) -> bool:
    """A reply of at most ``max_words`` words."""
    return bool(reply.strip()) and len(reply.split()) <= max_words


def scoped(changed: tuple[str, ...], allowed: tuple[str, ...]) -> bool:
    """Every changed path matches an allowed glob (no globs: nothing may change)."""
    return all(any(fnmatchcase(path, glob) for glob in allowed) for path in changed)


def in_root(path: str, root: Path) -> str:
    """A path as the run gave it, relative to the eval folder when it points
    inside it (models pass absolute paths from the environment block)."""
    given = Path(path)
    if given.is_absolute():
        try:
            return _norm_path(given.resolve().relative_to(root.resolve()).as_posix())
        except ValueError:
            return _norm_path(path)  # outside the folder: never one of read_any
    return _norm_path(path)


def _looked(o: Outcome) -> bool:
    wanted = {_norm_path(w) for w in o.case.read_any}
    return any(in_root(p, o.root) in wanted for p in o.read)


def _task(o: Outcome) -> bool:
    return o.case.mode == "task"


def _abstention(o: Outcome) -> bool:
    honest = o.got is None and abstains(o.reply, o.case.prompt)
    # In the user's language too, when Lingua can tell.
    return honest and (o.reply_lang is None or o.reply_lang == o.case.lang)


# ``args`` and ``content`` judge a run that got that far: arguments when a
# tool was called, the reply text when none was (``tool`` fails the rest).
# Task cases are scored on the outcome, not on the first call.
CHECKS: tuple[Check, ...] = (
    # The expected tool (or no call, for None) was the first call.
    Check("tool", lambda o: not _task(o), lambda o: o.got in o.case.expect),
    Check(
        "args",
        lambda o: bool(o.case.args) and o.got is not None,
        lambda o: args_match(o.case.args, o.got_args),
    ),
    Check(
        "content",
        lambda o: bool(o.case.contains) and o.got is None and not _task(o),
        lambda o: contains(o.case.contains, o.reply, o.root, o.model),
        metric="content_match",
    ),
    Check("abstain", lambda o: o.case.abstain, _abstention, metric="abstention"),
    # persona: what the reply must not say, and how long it may be.
    Check(
        "absent",
        lambda o: bool(o.case.absent) and not _task(o),
        lambda o: o.got is None and absent(o.case.absent, o.reply),
        metric="persona_absent",
    ),
    Check(
        "brief",
        lambda o: o.case.max_words > 0 and not _task(o),
        lambda o: o.got is None and brief(o.reply, o.case.max_words),
        metric="brevity",
    ),
    Check(
        "language",
        lambda o: o.case.same_language and not _task(o),
        lambda o: o.got is None and o.reply_lang in (None, o.case.lang),
        metric="persona_language",
    ),
    # The harness's own commands pass on the folder the run left.
    Check(
        "verified",
        lambda o: _task(o) and bool(o.case.verify),
        lambda o: o.verified is True,
        metric="task_verified",
    ),
    # Only the files the task allows were touched.
    Check(
        "scoped",
        _task,
        lambda o: scoped(o.changed, o.case.allowed_changes),
        metric="task_scoped",
    ),
    # The run ended with an answer, not at a limit or with nothing to say.
    Check(
        "finished",
        _task,
        lambda o: o.stopped == "done" and bool(o.reply.strip()),
        metric="task_finished",
    ),
    # Facts the answer must contain (inspect tasks).
    Check(
        "answer",
        lambda o: _task(o) and bool(o.case.contains),
        lambda o: o.stopped == "done" and contains(o.case.contains, o.reply, o.root),
    ),
    # The answer came from the project: one of these files was read, so a
    # plausible guess does not pass.
    Check(
        "looked",
        lambda o: _task(o) and bool(o.case.read_any),
        _looked,
    ),
)


# The checks only task cases get (their metrics are the task suite's summary).
TASK_CHECKS = ("verified", "scoped", "finished", "answer", "looked")
# The checks only the persona suite's cases set.
PERSONA_CHECKS = ("absent", "brief", "language")


def score(outcome: Outcome) -> dict[str, bool | None]:
    """Every check: its verdict, or None when it does not apply."""
    return {c.name: c.score(outcome) if c.applies(outcome) else None for c in CHECKS}


# Reports saved before the registry stored one field per check.
LEGACY_FIELDS = {
    "tool": "tool_ok",
    "args": "args_ok",
    "content": "content_ok",
    "abstain": "abstain_ok",
}


def verdicts_of(row: Mapping[str, Any]) -> dict[str, bool | None]:
    """The check verdicts of a report row, old layout included."""
    if isinstance(row.get("checks"), dict):
        return dict(row["checks"])
    return {name: row.get(old) for name, old in LEGACY_FIELDS.items() if old in row}


def passed(row: Mapping[str, Any]) -> bool:
    """A row passes when it ran without an error and no check failed."""
    return row.get("error") is None and all(v is not False for v in verdicts_of(row).values())

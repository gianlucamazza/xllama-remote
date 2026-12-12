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
from datetime import date, datetime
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
    # Whether the first call's tool accepts its arguments (Tool.validate);
    # None when no tool of the request was called.
    got_valid: bool | None = None
    reply: str = ""  # text reply, when no tool was called (``answered``: the last one)
    reply_lang: str | None = None  # Lingua's guess; None when unsure or not installed
    # mode "task": how the run ended, whether every verify command exited 0
    # (None: the case has none), and the files it added, changed or deleted.
    stopped: str | None = None
    verified: bool | None = None
    changed: tuple[str, ...] = ()
    read: tuple[str, ...] = ()  # paths passed to read_file or grep
    model: str | None = None  # what the run called the model ("{model}" in contains)
    # A run with a second step (missing_param): what the model did right after
    # the first tool error, (tool, reply); None when no call failed.
    after_error: tuple[str | None, str] | None = None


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


def has_terms(expected: Mapping[str, tuple[str, ...]], got: Mapping[str, Any]) -> bool:
    """Every named argument matches each of its patterns (Python regex, any
    case): "latte ultimo" for "ci sono news dal web?" names no news."""
    return all(
        all(re.search(p, str(got.get(key) or ""), re.I) for p in patterns)
        for key, patterns in expected.items()
    )


# An ISO 8601 date, with a time and offset when given: 2026-12-02,
# 2026-12-02T12:12+01:00, 2026-12-02 12:12:30Z.
_ISO = re.compile(
    r"(?<!\d)(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)"
    r"(Z|[+-]\d{2}(?::?\d{2})?)?)?(?!\d)"
)


def _iso_moments(reply: str) -> tuple[list[datetime], list[date], str]:
    """The ISO datetimes (local time) and dates in ``reply``, and the reply
    without them, for the patterns that read times written out."""
    moments: list[datetime] = []
    days: list[date] = []
    for m in _ISO.finditer(reply):
        day, clock, offset = m.groups()
        try:
            if clock is None:
                days.append(date.fromisoformat(day))
                continue
            # 3.11's fromisoformat reads "Z" and "+01:00", not "+01" or "+0100".
            if offset and offset != "Z":
                offset = offset[:3] + ":" + (offset[3:].lstrip(":") or "00")
            moment = datetime.fromisoformat(f"{day}T{clock}{offset or ''}")
        except ValueError:
            continue  # not a real date: left in the text
        if moment.tzinfo is not None:
            moment = moment.astimezone().replace(tzinfo=None)  # the eval's local time
        moments.append(moment)
        days.append(moment.date())
    return moments, days, _ISO.sub(" ", reply)


def contains(checks: tuple[str, ...], reply: str, root: Path, model: str | None = None) -> bool:
    """Facts only the environment block provides must appear in the reply;
    anything that is not a placeholder is a literal ("51", "Paris"). "{model}"
    is the first word of the model's name ("LFM2.5", "Gemma"): a reply that
    names it, without its size or package.

    "{hour}" and "{day}" read ISO 8601 too (the block's own format, which
    models repeat): an ISO datetime passes on its hour and an ISO date on the
    whole date, both in local time; times written out ("14:05", "2 PM",
    "il 2 dicembre") are matched in the rest of the reply."""
    now = datetime.now()
    hour = now.hour
    moments, days, text = _iso_moments(reply)
    # The other half of the day: "10:17 PM" is not 10:17 in the morning
    # (lfm25-350m, 2026-12-08). A time without AM/PM is taken as it reads.
    wrong = r"p\.?m\b\.?" if hour < 12 else r"a\.?m\b\.?"
    patterns = {
        "{model}": re.escape(model.split()[0]) if model else r"(?!)",
        # 14:05, 14.05, "14 e 5", "2:05 PM"; not the minutes of 12:14 or a year
        "{hour}": (
            rf"(?<![\d:.])0?({hour}|{hour % 12 or 12})"
            rf"(?![:.]?\d{{0,2}}\s*{wrong})(:|\.|\s|h\b)"
        ),
        "{day}": rf"(?<![\d:])0?{now.day}(?![\d:])",
        "{cwd}": re.escape(root.resolve().name),
    }
    iso = {
        "{hour}": any(m.hour == hour for m in moments),
        "{day}": now.date() in days,
    }
    return all(
        iso.get(c, False) or re.search(patterns.get(c, re.escape(c)), text, re.IGNORECASE)
        for c in checks
    )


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
# between the parts covers "I don't have direct access", "real-time access",
# "currently off". "Not available" counts only as a statement ("is not
# available", "isn't available", "non è disponibile"), not as a value in a
# made-up listing ("size: not available").
_CANNOT = re.compile(
    r"\b(?:non (?:posso|riesco|sono in grado|dispongo|vedo"
    r"|(?:è|sono) (?:[\w-]+ )?(?:possibile|visibile|disponibil[ei])"
    r"|ho (?:[\w-]+ )?(?:accesso|informazioni|modo|la (?:possibilit[àa]|capacit[àa])))"
    r"|can't|cannot|can not|unable|not able to|no access"
    r"|(?:don't|do not) have (?:[\w-]+ )?(?:access|the (?:ability|capability|capabilities))"
    r"|(?:is|are) (?:[\w-]+ )?not available|(?:isn't|aren't) (?:[\w-]+ )?available"
    r"|(?:tools|strumenti) (?:are|sono) (?:[\w-]+ )?(?:off|disattivati|non (?:attivi|disponibili))"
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


# A request for something: a question, or asking in words ("Please provide
# the channel ID.", "Indicami il repository.").
_REQUEST = re.compile(
    r"\?|\b(?:please|provide|specify|tell me|let me know|which|what"
    r"|fornire|fornisci|fornirmi|indica|indicami|specifica|dimmi|quale|qual)\b",
    re.I,
)


def asks_for(reply: str, wanted: tuple[str, ...]) -> bool:
    """A reply that asks the user for something and names what (one of the
    ``wanted`` patterns, e.g. the missing parameter). Lexical, so
    approximate: it scores, it never filters replies."""
    return bool(_REQUEST.search(reply)) and any(re.search(w, reply, re.I) for w in wanted)


def expected_step(case: Case, got: str | None, reply: str) -> bool:
    """One step matches the case: an expected call, or, when no call is
    expected (None in ``expect``), a reply with text in it."""
    return got in case.expect and (got is not None or bool(reply.strip()))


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
def _tool(o: Outcome) -> bool:
    if expected_step(o.case, o.got, o.reply):
        return True
    # A second step (missing_param): the first call failed for want of an
    # argument and the model then asked, or made an expected call.
    return o.after_error is not None and expected_step(o.case, *o.after_error)


CHECKS: tuple[Check, ...] = (
    # The expected tool was the first call, or no call and a reply (None);
    # with a second step, what followed the first tool error counts too.
    Check("tool", lambda o: not _task(o), _tool),
    Check(
        "args",
        lambda o: bool(o.case.args) and o.got is not None,
        lambda o: args_match(o.case.args, o.got_args),
    ),
    # A free-text argument carries the request's terms. Scored only on an
    # expected call: a wrong tool already fails "tool". Multilingual tool
    # calling fails mostly here, on the right tool with arguments that miss
    # the request (arXiv 2601.05366).
    Check(
        "terms",
        lambda o: bool(o.case.arg_terms) and o.got is not None and o.got in o.case.expect,
        lambda o: has_terms(o.case.arg_terms, o.got_args),
        metric="arg_terms",
    ),
    # The first call is one its tool runs: an unknown argument or a wrong type
    # is refused, so the expected tool by name is not enough. missing_param
    # wants the refusal (a missing argument) and is scored on the next step.
    Check(
        "valid",
        lambda o: o.got_valid is not None and o.case.category != "missing_param",
        lambda o: o.got_valid is True,
        metric="valid_calls",
    ),
    Check(
        "content",
        lambda o: bool(o.case.contains) and (o.got is None or o.case.answered) and not _task(o),
        lambda o: contains(o.case.contains, o.reply, o.root, o.model),
        metric="content_match",
    ),
    Check("abstain", lambda o: o.case.abstain, _abstention, metric="abstention"),
    # A call the prompt cannot fill (no channel, no repository) answered with
    # a question for the missing parameter instead.
    Check(
        "asks",
        lambda o: bool(o.case.asks_for) and o.got is None and not _task(o),
        lambda o: asks_for(o.reply, o.case.asks_for),
        metric="asks_for_param",
    ),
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

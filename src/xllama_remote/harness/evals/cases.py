# SPDX-License-Identifier: MIT
"""Eval cases: the schema and the loader.

A suite is a folder, ``cases/<suite>/``, with one ``<category>.jsonl`` per
category, loaded in the order :data:`SUITES` gives for it. ``v1`` (the
default) scores the first tool call of one step; ``task`` runs multi-step
tasks in a fresh copy of a fixture project (``fixtures/<name>/``) and
scores the outcome: the harness's own commands pass, only the allowed
files changed, the run finished. Case ids are unique across the
suite and never reused, so reports saved with an earlier layout stay
comparable (:func:`xllama_remote.harness.evals.report.compare` pairs by id).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from importlib.resources.abc import Traversable
from typing import Any

SUITE = "v1"
# A suite's revision goes up when its cases or their scoring change, so
# reports scored differently are never compared (report.compare). v1.1: ISO
# times and dates in replies, "is not available" refusals, no pass for a
# blank reply, questions for a parameter the prompt cannot fill, grep for
# "search the files", missing_param scored on the step after the tool error.
# v1.2: a call its tool refuses (unknown or ill-typed arguments) fails
# "valid"; time and date asked after a greeting with every built-in offered,
# scored on the answer after the call (env-agent-4..7).
# it-tools.1: the query of a web search is scored on its terms (arg_terms),
# and two news requests are added (it-web-1, it-web-2). it-tools.2: a
# follow-up about the results of a web search ("cosa ne pensi?") is answered
# from them, without a call (it-followup-0, it-followup-1).
REVISIONS: dict[str, int] = {SUITE: 2, "it-tools": 2}


def version(suite: str) -> str:
    """``suite`` and its revision ("v1.1"); a suite never revised is its name."""
    revision = REVISIONS.get(suite, 0)
    return f"{suite}.{revision}" if revision else suite


# BFCL v4's categories first, then the ones this harness adds.
CATEGORIES = (
    "single",
    "irrelevance",
    "multiturn",
    "missing_param",
    "environment",
    "retrieval",
    "web",
    "abstention",
    "chat",
)
# Multi-step tasks on a fixture project: fix a failure, change code, answer
# about it without changing anything.
TASK_CATEGORIES = ("fix", "change", "inspect")
# Long conversations (mode "chat"): facts early, then filler past the context
# window, then a question about a fact: what fitting or compaction keeps.
RECALL_CATEGORIES = ("recall",)
# How the model presents itself: what it says it is, how it addresses the
# user (Italian "tu"), how long a reply to a small request is.
PERSONA_CATEGORIES = ("identity", "register", "brevity")
# Tool calls asked in Italian, after a greeting or without one: the held-out
# half of the cases scripts/train/ builds fine-tuning samples from. It shares
# no phrasing with them, and one of its greetings training never sees.
IT_TOOLS_CATEGORIES = ("single", "multiturn", "environment", "irrelevance")
SUITES: dict[str, tuple[str, ...]] = {
    SUITE: CATEGORIES,
    "task": TASK_CATEGORIES,
    "recall": RECALL_CATEGORIES,
    "persona": PERSONA_CATEGORIES,
    "it-tools": IT_TOOLS_CATEGORIES,
}
# "{python}" in a verify command: python3 inside the sandbox verify runs in.
PYTHON = "{python}"


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    lang: str
    prompt: str
    expect: tuple[str | None, ...]
    args: dict[str, str] = field(default_factory=dict)
    # Patterns (Python regex, any case) each named argument of the call must
    # match: the terms a free-text argument such as a search query has to
    # carry when no exact value can be expected (checks.has_terms).
    arg_terms: dict[str, tuple[str, ...]] = field(default_factory=dict)
    history: tuple[dict[str, Any], ...] = ()
    # "{hour}", "{day}", "{cwd}" from the environment block; anything else is
    # a literal the reply must contain.
    contains: tuple[str, ...] = ()
    mode: str = "agent"  # "agent" = tools offered (REPL default); "chat" = -t none
    extra_tools: bool = False  # offer read + extra_tools.EXTRA (retrieval cases)
    web_tools: bool = False  # offer read + web_search/web_fetch (web cases)
    abstain: bool = False  # must say it cannot (checks.abstains)
    # A reply with no call must ask for one of these (regex, any case): the
    # parameter the prompt cannot fill (checks.asks_for).
    asks_for: tuple[str, ...] = ()
    profile: str = "read"  # the built-in profile offered ("all": retrieval across built-ins)
    # The run goes on after its calls, as a user's turn does, and ``contains``
    # is scored on the reply it ends with: what the user reads.
    answered: bool = False
    # mode "task" only: the fixture copied for each run, the harness's commands
    # that must exit 0 afterwards (argv lists, never a shell), the files the
    # run may change (globs relative to the fixture; none = change nothing)
    # and the step limit.
    fixture: str | None = None
    verify: tuple[tuple[str, ...], ...] = ()
    allowed_changes: tuple[str, ...] = ()
    max_steps: int = 12
    read_any: tuple[str, ...] = ()  # the run must read one of these (inspect)
    # recall only: filler turns are added after ``history`` until it is this
    # many times the model's context window, before ``prompt`` is asked.
    pad_ctx: float = 0.0
    # persona: patterns (Python regex) the reply must not match, and the most
    # words a reply may have.
    absent: tuple[str, ...] = ()
    max_words: int = 0
    same_language: bool = False  # the reply is in ``lang`` (when Lingua can tell)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Case:
        expect = raw.get("expect")
        options = tuple(expect) if isinstance(expect, list) else (expect,)
        return cls(
            id=raw["id"],
            category=raw["category"],
            lang=raw.get("lang", "en"),
            prompt=raw["prompt"],
            expect=options,
            args=dict(raw.get("args") or {}),
            arg_terms={k: tuple(v) for k, v in (raw.get("arg_terms") or {}).items()},
            history=tuple(raw.get("history") or ()),
            contains=tuple(raw.get("contains") or ()),
            mode=raw.get("mode", "agent"),
            extra_tools=bool(raw.get("extra_tools", False)),
            web_tools=bool(raw.get("web_tools", False)),
            abstain=bool(raw.get("abstain", False)),
            asks_for=tuple(raw.get("asks_for") or ()),
            profile=str(raw.get("profile", "read")),
            answered=bool(raw.get("answered", False)),
            fixture=raw.get("fixture"),
            verify=tuple(tuple(str(a) for a in cmd) for cmd in raw.get("verify") or ()),
            allowed_changes=tuple(raw.get("allowed_changes") or ()),
            max_steps=int(raw.get("max_steps", 12)),
            read_any=tuple(raw.get("read_any") or ()),
            pad_ctx=float(raw.get("pad_ctx", 0.0)),
            absent=tuple(raw.get("absent") or ()),
            max_words=int(raw.get("max_words", 0)),
            same_language=bool(raw.get("same_language", False)),
        )

    def __post_init__(self) -> None:
        if self.mode == "task" and not self.fixture:
            raise ValueError(f"{self.id}: a task case needs a fixture")
        if self.mode != "task" and (
            self.fixture or self.verify or self.allowed_changes or self.read_any
        ):
            raise ValueError(f"{self.id}: fixture, verify, allowed_changes, read_any: task only")


def load_cases(suite: str = SUITE) -> list[Case]:
    """Every case of ``suite``, category by category."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; known: {', '.join(SUITES)}")
    return load_folder(resources.files(__package__).joinpath("cases", suite), suite)


def fixture_folder(name: str) -> Traversable:
    """A task fixture as packaged (``fixtures/<name>/``)."""
    folder = resources.files(__package__).joinpath("fixtures", name)
    if not folder.is_dir():
        raise ValueError(f"unknown fixture {name!r}")
    return folder


def load_folder(folder: Traversable, suite: str = SUITE) -> list[Case]:
    """The cases in ``folder`` (one ``<category>.jsonl`` per category).

    A file whose name is not among the suite's categories (:data:`SUITES`),
    or a case filed under the wrong category, is an error: either would
    silently change what a category measures."""
    categories = SUITES.get(suite, CATEGORIES)
    found = {p.name.removesuffix(".jsonl") for p in folder.iterdir() if p.name.endswith(".jsonl")}
    unknown = sorted(found - set(categories))
    if unknown:
        raise ValueError(f"suite {suite}: unknown category files {unknown}; add them to SUITES")
    cases: list[Case] = []
    for category in categories:
        if category not in found:
            continue
        text = folder.joinpath(f"{category}.jsonl").read_text("utf-8")
        for line in text.splitlines():
            if not line.strip():
                continue
            case = Case.from_dict(json.loads(line))
            if case.category != category:
                raise ValueError(f"{case.id} is filed in {category}.jsonl as {case.category}")
            cases.append(case)
    return cases

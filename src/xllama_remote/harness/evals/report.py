# SPDX-License-Identifier: MIT
"""Results, the report, its summary, saving and comparing.

The summary is built from two registries: a line per check that declares a
``metric`` (:data:`xllama_remote.harness.evals.checks.CHECKS`) and the
diagnostic metrics in :data:`METRICS` (retrieval recall, cached tokens…).
:data:`SHOWN` is what ``xlr model eval`` prints; ``--json`` has everything.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from xllama_remote.harness.evals import stats
from xllama_remote.harness.evals.cases import SUITE, version
from xllama_remote.harness.evals.checks import CHECKS, PERSONA_CHECKS, TASK_CHECKS, passed


@dataclass
class CaseResult:
    id: str
    category: str
    lang: str
    expect: list[str | None]
    got: str | None
    got_args: dict[str, Any]
    # Check name -> verdict, None when it does not apply (checks.CHECKS).
    checks: dict[str, bool | None]
    text_instead_of_call: bool
    reply_lang: str | None
    lang_ok: bool | None
    seconds: float
    error: str | None = None
    reply: str = ""
    offered: list[str] = field(default_factory=list)
    offered_ok: bool | None = None  # an expected tool was offered (None: no call expected)
    trial: int = 0  # 0..repeat-1; reports before --repeat have one trial
    # missing_param only: after the first tool error (missing argument, a path
    # that is a directory or does not exist), the next reply asked the user
    # (True) or called a tool again (False); None = no error.
    asked_after_error: bool | None = None
    # missing_param only: the first step alone matched the case (an expected
    # call, or a reply with text); the case is scored with its second step.
    first_step_ok: bool | None = None
    # From the backend's usage, when it reports them (cached: reused from its
    # prompt cache; xllama #595, llama.cpp, vLLM, OpenRouter).
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None  # inside completion_tokens (xllama #585)
    # The last request's finish_reason: with an empty reply, "length" means the
    # budget ran out (inside the reasoning when reasoning_tokens is all of it).
    finish_reason: str | None = None
    # mode "task": how the run ended, its steps, whether the verify commands
    # passed (None: the case has none) and the paths it added, changed or deleted.
    stopped: str | None = None
    steps: int | None = None
    verified: bool | None = None
    changed: list[str] = field(default_factory=list)
    read: list[str] = field(default_factory=list)  # paths given to read_file/grep
    # One entry per request of the run (harness.agent.StepTrace.as_dict):
    # its finish_reason, own usage, tool calls and whether it was empty.
    trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        """No tool call and no reply text, without a request error."""
        return self.got is None and not self.reply.strip() and self.error is None

    @property
    def ok(self) -> bool:
        return passed(asdict(self))


def _fraction(items: list[CaseResult], hit: Callable[[CaseResult], bool]) -> str:
    return f"{sum(hit(r) for r in items)}/{len(items)}"


def _empty_replies(results: list[CaseResult]) -> str:
    empty = [r for r in results if r.empty]
    causes: defaultdict[str, int] = defaultdict(int)
    for r in empty:
        causes[r.finish_reason or "unknown"] += 1
    detail = ", ".join(f"{k} {v}" for k, v in sorted(causes.items()))
    return f"{len(empty)}/{len(results)}" + (f" ({detail})" if empty else "")


def _tokens(results: list[CaseResult], part: str, whole: str, missing: str) -> str:
    rows = [r for r in results if getattr(r, part) is not None and getattr(r, whole)]
    if not rows:
        return f"n/a (the backend does not report {missing})"
    return f"{sum(getattr(r, part) or 0 for r in rows)}/{sum(getattr(r, whole) or 0 for r in rows)}"


def _empty_steps(results: list[CaseResult]) -> str:
    """Requests that answered with no text and no call, by finish_reason, over
    every request of every run: where a multi-step run stalls, and why."""
    steps = [s for r in results for s in r.trace]
    empty = [s for s in steps if s.get("empty")]
    causes: defaultdict[str, int] = defaultdict(int)
    for s in empty:
        causes[str(s.get("finish_reason") or "unknown")] += 1
    detail = ", ".join(f"{k} {v}" for k, v in sorted(causes.items()))
    return f"{len(empty)}/{len(steps)}" + (f" ({detail})" if empty else "")


def _median(values: list[int]) -> int | str:
    return sorted(values)[len(values) // 2] if values else "n/a"


def _language(results: list[CaseResult]) -> str:
    judged = [r for r in results if r.lang_ok is not None]
    if not judged:
        return "n/a (pip install xllama-remote[eval])"
    return _fraction(judged, lambda r: bool(r.lang_ok))


# Diagnostic metrics: name -> value over all results (any order of rows).
METRICS: dict[str, Callable[[list[CaseResult]], Any]] = {
    "empty_replies": _empty_replies,
    "retrieval_recall": lambda rs: _fraction(
        [r for r in rs if r.offered_ok is not None], lambda r: bool(r.offered_ok)
    ),
    "asked_after_error": lambda rs: _fraction(
        [r for r in rs if r.asked_after_error is not None], lambda r: bool(r.asked_after_error)
    ),
    "first_step_ok": lambda rs: _fraction(
        [r for r in rs if r.first_step_ok is not None], lambda r: bool(r.first_step_ok)
    ),
    "prompt_tokens_cached": lambda rs: _tokens(
        rs, "cached_tokens", "prompt_tokens", "cached_tokens"
    ),
    "completion_tokens_reasoning": lambda rs: _tokens(
        rs, "reasoning_tokens", "completion_tokens", "reasoning_tokens"
    ),
    "text_instead_of_call": lambda rs: (
        f"{sum(r.text_instead_of_call for r in rs)}/{sum(None not in r.expect for r in rs)}"
    ),
    "language_match": _language,
    "median_seconds": lambda rs: round(sorted(r.seconds for r in rs)[len(rs) // 2], 2) if rs else 0,
}
# Only in a task report's summary (a v1 summary keeps its keys).
TASK_METRICS: dict[str, Callable[[list[CaseResult]], Any]] = {
    "median_steps": lambda rs: _median([r.steps for r in rs if r.steps is not None]),
    "empty_steps": lambda rs: _empty_steps(rs),
}
# What the CLI prints after the headline, in this order, per suite.
SHOWN = (
    "by_category",
    "retrieval_recall",
    "text_instead_of_call",
    "language_match",
    "prompt_tokens_cached",
    "completion_tokens_reasoning",
    "empty_replies",
    *(c.metric for c in CHECKS if c.metric and c.name not in TASK_CHECKS + PERSONA_CHECKS),
)
TASK_SHOWN = (
    "by_category",
    *(c.metric for c in CHECKS if c.metric and c.name in TASK_CHECKS),
    "median_steps",
    "empty_steps",
    "empty_replies",
    "completion_tokens_reasoning",
    "prompt_tokens_cached",
)
# A recall report is a v1-style report of chat cases: the reply's content and language.
RECALL_SHOWN = ("by_category", "language_match", "prompt_tokens_cached", "empty_replies")
PERSONA_SHOWN = (
    "by_category",
    *(c.metric for c in CHECKS if c.metric and c.name in PERSONA_CHECKS),
    "language_match",
    "empty_replies",
)
SHOWN_BY_SUITE = {
    "v1": SHOWN,
    "task": TASK_SHOWN,
    "recall": RECALL_SHOWN,
    "persona": PERSONA_SHOWN,
    "it-tools": SHOWN,  # the v1 tool-use checks, on Italian requests
}


def check_metrics(results: list[CaseResult], suite: str = "v1") -> dict[str, str]:
    """One "passed/applicable" line per check of ``suite`` that declares a metric."""
    task, persona = suite == "task", suite == "persona"
    out: dict[str, str] = {}
    for check in CHECKS:
        if (
            check.metric
            and (check.name in TASK_CHECKS) == task
            and (persona or check.name not in PERSONA_CHECKS)
        ):
            verdicts = [r.checks.get(check.name) for r in results]
            judged = [v for v in verdicts if v is not None]
            out[check.metric] = f"{sum(judged)}/{len(judged)}"
    return out


@dataclass
class EvalReport:
    suite: str
    model: str | None
    variant: str
    base_url: str
    xlr_version: str
    started: str
    results: list[CaseResult] = field(default_factory=list)
    trials: int = 1
    seed: int | None = None  # trial t sends seed + t
    # The suite's cases and scoring ("v1.1"); compare refuses another.
    suite_version: str = ""

    def __post_init__(self) -> None:
        self.suite_version = self.suite_version or version(self.suite)

    def summary(self) -> dict[str, Any]:
        by_cat: dict[str, list[CaseResult]] = defaultdict(list)
        for r in self.results:
            by_cat[r.category].append(r)
        return {
            "passed": sum(r.ok for r in self.results),
            "total": len(self.results),
            "by_category": {k: _fraction(v, lambda r: r.ok) for k, v in sorted(by_cat.items())},
            **check_metrics(self.results, self.suite),
            **{name: metric(self.results) for name, metric in METRICS.items()},
            **(
                {name: metric(self.results) for name, metric in TASK_METRICS.items()}
                if self.suite == "task"
                else {}
            ),
            **rates(self.results, self.trials),
        }

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["summary"] = self.summary()
        return data


def _per_case(rows: list[dict[str, Any]]) -> dict[str, list[bool]]:
    """Case id → pass/fail per trial, in trial order."""
    out: dict[str, list[bool]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r.get("trial", 0)):
        out[r["id"]].append(passed(r))
    return out


def rates(results: list[CaseResult], trials: int) -> dict[str, Any]:
    """pass^1 with a 95% interval over cases, and pass^k when there are k > 1 trials."""
    per = _per_case([asdict(r) for r in results])
    values = [sum(v) / len(v) for v in per.values()]
    low, high = stats.bootstrap_mean(values)
    out: dict[str, Any] = {
        "trials": trials,
        "pass_rate": round(sum(values) / len(values), 3) if values else 0.0,
        "pass_rate_ci95": [round(low, 3), round(high, 3)],
    }
    if trials > 1:
        out["pass_all_trials"] = f"{sum(all(v) for v in per.values())}/{len(per)}"
    return out


def reports_dir() -> Path:
    from platformdirs import user_data_dir

    return Path(user_data_dir("xlr", "gianlucamazza")) / "evals"


def save(report: EvalReport, directory: Path | None = None) -> Path:
    target = directory or reports_dir()
    target.mkdir(parents=True, exist_ok=True)
    safe = (report.model or "default").replace("/", "_")
    stamp = report.started.replace(":", "").replace("-", "")
    # v1 keeps its historical names; other suites say which they are.
    suite = "" if report.suite == "v1" else f"{report.suite}-"
    path = target / f"{safe}-{suite}{report.variant}-{stamp}.json"
    path.write_text(json.dumps(report.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class IncomparableReports(ValueError):
    """Two reports of different suite versions: the same case id was scored
    differently, so a paired comparison would measure the change of scoring."""


def version_of(report: dict[str, Any]) -> str:
    """A saved report's suite version; reports before versions are their suite's
    first one (``v1``)."""
    return str(report.get("suite_version") or report.get("suite") or SUITE)


def check_comparable(current: str, baseline: dict[str, Any]) -> None:
    """Raise :class:`IncomparableReports` unless ``baseline`` was scored as
    ``current`` (a suite version) is."""
    before = version_of(baseline)
    if before != current:
        raise IncomparableReports(
            f"the baseline is suite {before} and this run is suite {current}: cases or scoring"
            " changed between them, so the comparison would measure that; run the baseline again"
        )


def compare(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Paired comparison on the cases both reports ran; the unit is the case.

    Trials of one case are correlated, so every statistic is per case: its
    pass rate in each report (any number of trials), the mean difference with
    a bootstrap interval over cases, and an exact sign test on the cases that
    got better vs worse (McNemar's exact test when each report has one trial).
    A case is listed as fixed or broken only when its rate moved by >= 0.5.
    Reports saved before the check registry are read too (checks.verdicts_of).
    Reports of different suite versions are refused (:func:`check_comparable`).
    """
    check_comparable(version_of(current), baseline)
    now, before = _per_case(current["results"]), _per_case(baseline["results"])
    common = sorted(set(now) & set(before))

    def rate(per: dict[str, list[bool]], case: str) -> float:
        return sum(per[case]) / len(per[case])

    diffs = {c: rate(now, c) - rate(before, c) for c in common}
    better = sum(d > 0 for d in diffs.values())
    worse = sum(d < 0 for d in diffs.values())
    low, high = stats.bootstrap_mean(list(diffs.values()))

    def mean_rate(per: dict[str, list[bool]]) -> float:
        return sum(rate(per, c) for c in common) / len(common) if common else 0.0

    return {
        "suite_version": version_of(current),
        "cases": len(common),
        "pass_rate": f"{mean_rate(before):.0%} → {mean_rate(now):.0%}",
        "pass_rate_change": round(mean_rate(now) - mean_rate(before), 3),
        "change_ci95": [round(low, 3), round(high, 3)],
        "cases_changed": {"better": better, "worse": worse},
        "p_value": round(stats.sign_test(better, worse), 4),
        "within_noise": low <= 0 <= high,
        "fixed": sorted(c for c, d in diffs.items() if d >= 0.5),
        "broken": sorted(c for c, d in diffs.items() if d <= -0.5),
    }

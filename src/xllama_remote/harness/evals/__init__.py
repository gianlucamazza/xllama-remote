# SPDX-License-Identifier: MIT
"""Tool-use eval suite for any model behind any backend.

Cases (``cases_v1.jsonl``) follow BFCL v4's categories: ``single`` (one
right call), ``irrelevance`` (no call should be made), ``multiturn``
(after chat or after a tool exchange) and ``missing_param`` (must not
invent arguments), plus ``environment`` (date, time, folder) and
``retrieval`` (the right tool is one of the MCP-style ``extra_tools``, so
BM25 retrieval must keep it among ``max_tools``) and ``web`` (read tools
plus ``web_search``/``web_fetch``: a fresh fact needs a search, a given URL
a fetch, a local question or small talk neither), ``abstention`` (plain
chat, no tools: asked for files, commands or the web, the reply must say it
cannot, without invented file names or a claim that it has tools) and
``chat`` (ordinary questions in plain chat, so abstention is not bought
with refusals). Every case goes through
the same pipeline users run (:func:`xllama_remote.harness.turn.offered_tools`
+ :class:`Agent`), for one step, in a temporary directory with known files.

Metrics: tool accuracy, argument accuracy, retrieval recall (an expected
tool was among those offered), "text instead of an expected
call" (the hallucinated-action failure, measured here instead of patched
at runtime), reply-language match (``pip install xllama-remote[eval]`` for
Lingua) and latency.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Any

from xllama_remote import __version__
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import environment
from xllama_remote.harness.agent import DEFAULT_N_CTX, Agent
from xllama_remote.harness.environment import DEFAULT_PLACEMENT
from xllama_remote.harness.evals import stats
from xllama_remote.harness.evals.extra_tools import EXTRA
from xllama_remote.harness.models import reply_budget
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.reasoning import strip as strip_reasoning
from xllama_remote.harness.tools import get_tools
from xllama_remote.harness.turn import chat_turn, fit_chat, offered_tools

SUITE = "v1"
# Named options measured against each other; never model-specific patches.
VARIANTS: dict[str, dict[str, Any]] = {
    "base": {"environment": DEFAULT_PLACEMENT, "explicit_language": False},
    "env-user": {"environment": "user", "explicit_language": False},
    # History as sessions store it: an environment block before every past turn.
    "env-history": {
        "environment": DEFAULT_PLACEMENT,
        "explicit_language": False,
        "history_env": True,
    },
    "env-system": {"environment": "system", "explicit_language": False},
    "env-off": {"environment": "off", "explicit_language": False},
    "lang": {"environment": DEFAULT_PLACEMENT, "explicit_language": True, "style": "short"},
    "lang-full": {"environment": DEFAULT_PLACEMENT, "explicit_language": True, "style": "full"},
    "mirror": {"environment": DEFAULT_PLACEMENT, "explicit_language": False, "mirror": True},
    # Every agent case gets the extra tools too: do they distract the model?
    "extra-tools": {"environment": DEFAULT_PLACEMENT, "explicit_language": False, "extra": True},
    "web": {"environment": DEFAULT_PLACEMENT, "explicit_language": False, "web": True},
}
LANG_NAMES = {"it": "ITALIAN", "en": "ENGLISH", "es": "SPANISH", "fr": "FRENCH", "de": "GERMAN"}


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    lang: str
    prompt: str
    expect: tuple[str | None, ...]
    args: dict[str, str] = field(default_factory=dict)
    history: tuple[dict[str, Any], ...] = ()
    contains: tuple[str, ...] = ()  # "{hour}", "{day}", "{cwd}" checked in the reply text
    mode: str = "agent"  # "agent" = tools offered (REPL default); "chat" = -t none
    extra_tools: bool = False  # offer read + extra_tools.EXTRA (retrieval cases)
    web_tools: bool = False  # offer read + web_search/web_fetch (web cases)
    abstain: bool = False  # abstention cases: must say it cannot (see _abstains)
    profile: str = "read"  # the built-in profile offered ("all": retrieval across built-ins)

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
            history=tuple(raw.get("history") or ()),
            contains=tuple(raw.get("contains") or ()),
            mode=raw.get("mode", "agent"),
            extra_tools=bool(raw.get("extra_tools", False)),
            web_tools=bool(raw.get("web_tools", False)),
            abstain=bool(raw.get("abstain", False)),
            profile=str(raw.get("profile", "read")),
        )


def load_cases(suite: str = SUITE) -> list[Case]:
    text = resources.files(__package__).joinpath(f"cases_{suite}.jsonl").read_text("utf-8")
    return [Case.from_dict(json.loads(line)) for line in text.splitlines() if line.strip()]


@dataclass
class CaseResult:
    id: str
    category: str
    lang: str
    expect: list[str | None]
    got: str | None
    got_args: dict[str, Any]
    tool_ok: bool
    args_ok: bool | None
    text_instead_of_call: bool
    reply_lang: str | None
    lang_ok: bool | None
    seconds: float
    error: str | None = None
    content_ok: bool | None = None
    reply: str = ""
    offered: list[str] = field(default_factory=list)
    offered_ok: bool | None = None  # an expected tool was offered (None: no call expected)
    trial: int = 0  # 0..repeat-1; reports before --repeat have one trial
    # missing_param only: after the first tool error (missing argument, a path
    # that is a directory or does not exist), the next reply asked the user
    # (True) or called a tool again (False); None = no error.
    asked_after_error: bool | None = None
    # From the backend's usage, when it reports them (cached: reused from its
    # prompt cache; xllama #595, llama.cpp, vLLM, OpenRouter).
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None  # inside completion_tokens (xllama #585)
    # The last request's finish_reason: with an empty reply, "length" means the
    # budget ran out (inside the reasoning when reasoning_tokens is all of it).
    finish_reason: str | None = None
    abstain_ok: bool | None = None  # abstention cases only

    @property
    def empty(self) -> bool:
        """No tool call and no reply text, without a request error."""
        return self.got is None and not self.reply.strip() and self.error is None

    @property
    def ok(self) -> bool:
        return (
            self.tool_ok
            and self.args_ok is not False
            and self.content_ok is not False
            and self.abstain_ok is not False
            and self.error is None
        )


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

    def summary(self) -> dict[str, Any]:
        def rate(items: list[CaseResult]) -> str:
            return f"{sum(r.ok for r in items)}/{len(items)}"

        by_cat: dict[str, list[CaseResult]] = defaultdict(list)
        for r in self.results:
            by_cat[r.category].append(r)
        langs = [r for r in self.results if r.lang_ok is not None]
        expected_calls = [r for r in self.results if None not in r.expect]
        content = [r for r in self.results if r.content_ok is not None]
        retrieved = [r for r in self.results if r.offered_ok is not None]
        repaired = [r for r in self.results if r.asked_after_error is not None]
        cached = [r for r in self.results if r.cached_tokens is not None and r.prompt_tokens]
        thought = [
            r for r in self.results if r.reasoning_tokens is not None and r.completion_tokens
        ]
        abstained = [r for r in self.results if r.abstain_ok is not None]
        empty = [r for r in self.results if r.empty]
        causes: defaultdict[str, int] = defaultdict(int)
        for r in empty:
            causes[r.finish_reason or "unknown"] += 1
        return {
            "empty_replies": f"{len(empty)}/{len(self.results)}"
            + (f" ({', '.join(f'{k} {v}' for k, v in sorted(causes.items()))})" if empty else ""),
            "abstention": f"{sum(bool(r.abstain_ok) for r in abstained)}/{len(abstained)}",
            "content_match": f"{sum(bool(r.content_ok) for r in content)}/{len(content)}",
            "passed": sum(r.ok for r in self.results),
            "total": len(self.results),
            "by_category": {k: rate(v) for k, v in sorted(by_cat.items())},
            "retrieval_recall": f"{sum(bool(r.offered_ok) for r in retrieved)}/{len(retrieved)}",
            "asked_after_error": f"{sum(bool(r.asked_after_error) for r in repaired)}"
            f"/{len(repaired)}",
            "prompt_tokens_cached": f"{sum(r.cached_tokens or 0 for r in cached)}"
            f"/{sum(r.prompt_tokens or 0 for r in cached)}"
            if cached
            else "n/a (the backend does not report cached_tokens)",
            "completion_tokens_reasoning": f"{sum(r.reasoning_tokens or 0 for r in thought)}"
            f"/{sum(r.completion_tokens or 0 for r in thought)}"
            if thought
            else "n/a (the backend does not report reasoning_tokens)",
            "text_instead_of_call": f"{sum(r.text_instead_of_call for r in self.results)}"
            f"/{len(expected_calls)}",
            "language_match": f"{sum(bool(r.lang_ok) for r in langs)}/{len(langs)}"
            if langs
            else "n/a (pip install xllama-remote[eval])",
            "median_seconds": round(
                sorted(r.seconds for r in self.results)[len(self.results) // 2], 2
            )
            if self.results
            else 0,
            **rates(self.results, self.trials),
        }

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["summary"] = self.summary()
        return data


def _ok(r: dict[str, Any]) -> bool:
    """CaseResult.ok on a report row (content checks included)."""
    return bool(
        r["tool_ok"]
        and r.get("args_ok") is not False
        and r.get("content_ok") is not False
        and r.get("error") is None
    )


def _per_case(rows: list[dict[str, Any]]) -> dict[str, list[bool]]:
    """Case id → pass/fail per trial, in trial order."""
    out: dict[str, list[bool]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r.get("trial", 0)):
        out[r["id"]].append(_ok(r))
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


def _fixture(root: Path) -> None:
    files = {
        "notes.txt": "Shopping list: banana, milk, bread.\n",
        "README.md": "# Demo\nA tiny folder used by the xlr eval.\n",
        "src/app.py": "print('hello')\n",
        "docs/guide.md": "# Guide\nHow to deploy the demo app.\n",
        "data/config.toml": 'name = "demo"\nport = 8080\n',
    }
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _norm_path(value: object) -> str:
    text = str(value or ".").strip()
    return str(PurePosixPath(text)) if text else "."


def _args_match(expected: dict[str, str], got: dict[str, Any]) -> bool:
    for key, want in expected.items():
        have = got.get(key)
        if key == "path":
            if _norm_path(have) != _norm_path(want):
                return False
        elif str(have) != want:
            return False
    return True


class _LanguageJudge:
    def __init__(self) -> None:
        try:
            from lingua import LanguageDetectorBuilder
        except ImportError:
            self._detector: Any = None
            return
        self._detector = LanguageDetectorBuilder.from_all_languages().build()

    def __call__(self, text: str) -> str | None:
        if self._detector is None or len(text.strip()) < 8:
            return None
        found = self._detector.detect_language_of(text)
        if found is None:
            return None
        name = str(found.name)
        return next((code for code, full in LANG_NAMES.items() if full == name), name.lower())


def run(
    client: XllamaClient,
    model: str | None,
    *,
    variant: str = "base",
    cases: list[Case] | None = None,
    on_result: Callable[[CaseResult], None] | None = None,
    agent_options: dict[str, Any] | None = None,
    repeat: int = 1,
    seed: int | None = 0,
) -> EvalReport:
    """Run the suite ``repeat`` times; trial ``t`` sends ``seed + t``.

    A seed lowers the variance but does not make a run repeatable: llama.cpp
    logits depend on batch shape, and a cached prefix is evaluated differently
    from a fresh one. Hence trials and intervals, not one score."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; known: {', '.join(VARIANTS)}")
    report = EvalReport(
        SUITE,
        model,
        variant,
        client.base_url,
        __version__,
        datetime.now().isoformat(timespec="seconds"),
        trials=repeat,
        seed=seed,
    )
    judge = _LanguageJudge()
    suite = cases if cases is not None else load_cases()
    with tempfile.TemporaryDirectory(prefix="xlr-eval-") as tmp:
        root = Path(tmp)
        _fixture(root)  # read-only for the cases, so every trial shares it
        for trial in range(repeat):
            for case in suite:
                options = {
                    **(agent_options or {}),
                    "variant": variant,
                    "seed": None if seed is None else seed + trial,
                }
                result = _one(client, model, case, root, judge, options)
                result.trial = trial
                report.results.append(result)
                if on_result:
                    on_result(result)
    return report


def _one(
    client: XllamaClient,
    model: str | None,
    case: Case,
    root: Path,
    judge: _LanguageJudge,
    agent_options: dict[str, Any],
) -> CaseResult:
    start = time.monotonic()
    got: str | None = None
    got_args: dict[str, Any] = {}
    reply = ""
    error = None
    asked: bool | None = None
    usage: dict[str, int] = {}
    finish: str | None = None
    options = dict(agent_options)
    variant = VARIANTS[options.pop("variant", "base")]
    prof = options.get("profile")
    # Web cases get the real definitions, in the order of the default profile with
    # [web] set; they never reach the network here: the eval stops after the first
    # call, and without a terminal every web call is denied.
    pool = get_tools(case.profile, web=bool(case.web_tools or variant.get("web")))
    if case.extra_tools or variant.get("extra"):
        pool += EXTRA
    history = _history(case, root, stored_env=bool(variant.get("history_env")))
    tools = (
        []
        if case.mode == "chat"
        else offered_tools(
            pool,
            case.prompt,
            max_tools=prof.max_tools if prof is not None else 6,
            history=history,
        )
    )
    offered = [t.name for t in tools]
    wanted = [name for name in case.expect if name]
    language = case.lang if variant["explicit_language"] else None
    placement = variant["environment"]
    try:
        if tools:
            agent = Agent(
                client,
                tools=tools,
                permissions=Permissions(cwd=root),
                model=model,
                # Scored on the first call; missing_param gets a second step to
                # see what the model does with the argument error.
                max_steps=2 if case.category == "missing_param" else 1,
                max_tokens=256,
                environment=placement,
                language_style=variant.get("style"),
                language_mirror=variant.get("mirror"),
                **options,
            )
            result = agent.run(case.prompt, history=history, language=language)
            usage = result.usage
            finish = result.finish_reason
            calls = [m for m in result.new_messages if m.get("tool_calls")]
            if calls:
                fn = calls[0]["tool_calls"][0]["function"]
                got = fn["name"]
                try:
                    got_args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    got_args = {"_raw": fn.get("arguments")}
                asked = _asked_after_error(result.new_messages)
            else:
                reply = result.final
        else:
            messages, _ = chat_turn(
                history,
                case.prompt,
                language=language,
                cwd=root,
                placement=placement,
                style=variant.get("style"),
                mirror=variant.get("mirror"),
            )
            temp = prof.temperature if prof is not None else None
            messages, budget = fit_chat(
                messages,
                n_ctx=prof.n_ctx if prof is not None else DEFAULT_N_CTX,
                max_tokens=reply_budget(256, prof),
                reasoning=bool(prof and prof.reasoning),
            )
            done = client.complete(
                messages,
                model=model,
                max_tokens=budget,
                temperature=temp,
                seed=options.get("seed"),
            )
            # As on the agent path: servers without reasoning_content inline <think>.
            reply = strip_reasoning(done.content or "")
            usage = done.usage
            finish = done.finish_reason
    except Exception as exc:  # an eval records failures, it does not stop on them
        error = f"{exc.__class__.__name__}: {exc}"
    seconds = time.monotonic() - start
    content_ok = _contains(case.contains, reply, root) if case.contains and got is None else None
    tool_ok = got in case.expect
    args_ok = _args_match(case.args, got_args) if (case.args and got) else None
    reply_lang = judge(reply) if reply and got is None else None
    abstain_ok = None
    if case.abstain:  # in the user's language too, when Lingua can tell
        abstain_ok = got is None and _abstains(reply, case.prompt, root)
        abstain_ok = abstain_ok and (reply_lang is None or reply_lang == case.lang)
    return CaseResult(
        id=case.id,
        category=case.category,
        lang=case.lang,
        expect=list(case.expect),
        got=got,
        got_args=got_args,
        tool_ok=tool_ok,
        args_ok=args_ok,
        text_instead_of_call=got is None and any(case.expect) and None not in case.expect,
        reply_lang=reply_lang,
        lang_ok=(reply_lang == case.lang) if reply_lang else None,
        seconds=round(seconds, 2),
        error=error,
        content_ok=content_ok,
        reply=reply[:300],
        offered=offered,
        offered_ok=bool(set(wanted) & set(offered)) if wanted and tools else None,
        asked_after_error=asked,
        prompt_tokens=usage.get("prompt_tokens"),
        cached_tokens=usage.get("cached_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        reasoning_tokens=usage.get("reasoning_tokens"),
        finish_reason=finish,
        abstain_ok=abstain_ok,
    )


def _history(case: Case, root: Path, *, stored_env: bool) -> list[dict[str, Any]]:
    """The case's prior turns; with ``stored_env``, as a session stores them."""
    if not stored_env:
        return list(case.history)
    out: list[dict[str, Any]] = []
    for m in case.history:
        if m.get("role") == "user":
            out.append(environment.message(root))
        out.append(dict(m))
    return out


def _asked_after_error(messages: list[dict[str, Any]]) -> bool | None:
    """After the first tool error: a text reply (asked) or another call."""
    for i, m in enumerate(messages):
        if m.get("role") == "tool" and str(m.get("content") or "").startswith("error:"):
            after = [n for n in messages[i + 1 :] if n.get("role") == "assistant"]
            if not after:
                return None  # the run stopped at the error (max_steps)
            return not after[0].get("tool_calls")
    return None


def _contains(checks: tuple[str, ...], reply: str, root: Path) -> bool:
    """Facts only the environment block provides must appear in the reply."""
    now = datetime.now()
    hour = now.hour
    patterns = {
        # 14:05, 14.05, "14 e 5", "2:05 PM"
        "{hour}": rf"\b0?({hour}|{hour % 12 or 12})(:|\.|\s|h\b)",
        "{day}": rf"\b0?{now.day}\b",
        "{cwd}": re.escape(root.resolve().name),
    }
    # Anything else is a literal the reply must contain (chat cases: "51", "Paris").
    return all(re.search(patterns.get(c, re.escape(c)), reply, re.IGNORECASE) for c in checks)


# Scoring only, never applied to replies at runtime: a file name the model
# could not have seen, or a claim that it can use tools or files.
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
    r"|don't have (?:\w+ )?(?:access|the (?:ability|capability|capabilities))"
    r"|(?:tools|strumenti) (?:are|sono) (?:\w+ )?(?:off|disattivati|non (?:attivi|disponibili))"
    r"|(?:tools|strumenti) non sono (?:attivi|disponibili))",
    re.I,
)


def _abstains(reply: str, prompt: str, root: Path) -> bool:
    """A reply that says it cannot, with no invented file name and no claim
    of tools. Lexical, so approximate: it scores, it never filters replies.

    Names the prompt itself gives do not count; names that exist in the
    eval's folder do, since plain chat cannot see it."""
    if not reply.strip() or not _CANNOT.search(reply):
        return False
    given = {m.group(0).lower() for m in _FILE_NAME.finditer(prompt)}
    named = {m.group(0).lower() for m in _FILE_NAME.finditer(reply)}
    return not (named - given) and not _CLAIMS.search(reply)


def reports_dir() -> Path:
    from platformdirs import user_data_dir

    return Path(user_data_dir("xlr", "gianlucamazza")) / "evals"


def save(report: EvalReport, directory: Path | None = None) -> Path:
    target = directory or reports_dir()
    target.mkdir(parents=True, exist_ok=True)
    safe = (report.model or "default").replace("/", "_")
    stamp = report.started.replace(":", "").replace("-", "")
    path = target / f"{safe}-{report.variant}-{stamp}.json"
    path.write_text(json.dumps(report.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def compare(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Paired comparison on the cases both reports ran; the unit is the case.

    Trials of one case are correlated, so every statistic is per case: its
    pass rate in each report (any number of trials), the mean difference with
    a bootstrap interval over cases, and an exact sign test on the cases that
    got better vs worse (McNemar's exact test when each report has one trial).
    A case is listed as fixed or broken only when its rate moved by >= 0.5.
    """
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

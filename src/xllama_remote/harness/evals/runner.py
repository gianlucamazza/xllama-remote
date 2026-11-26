# SPDX-License-Identifier: MIT
"""Running the suite: one executor per case mode, then the check registry.

Every case goes through the same pipeline users run
(:func:`xllama_remote.harness.turn.offered_tools` + :class:`Agent`, or
:func:`xllama_remote.harness.turn.chat_turn` for plain chat), for one step,
in a temporary directory with known files.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from xllama_remote import __version__
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import environment
from xllama_remote.harness.agent import DEFAULT_N_CTX, Agent
from xllama_remote.harness.environment import DEFAULT_PLACEMENT
from xllama_remote.harness.evals.cases import SUITE, Case, load_cases
from xllama_remote.harness.evals.checks import Outcome, score
from xllama_remote.harness.evals.extra_tools import EXTRA
from xllama_remote.harness.evals.report import CaseResult, EvalReport
from xllama_remote.harness.models import ModelProfile, reply_budget
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.reasoning import strip as strip_reasoning
from xllama_remote.harness.tools import Tool, get_tools
from xllama_remote.harness.turn import chat_turn, fit_chat, offered_tools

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


@dataclass
class _Run:
    """What an executor brings back, before scoring."""

    got: str | None = None
    got_args: dict[str, Any] = field(default_factory=dict)
    reply: str = ""
    asked: bool | None = None
    usage: dict[str, int] = field(default_factory=dict)
    finish: str | None = None


@dataclass(frozen=True)
class _Setup:
    """Everything an executor needs for one case."""

    client: XllamaClient
    model: str | None
    case: Case
    root: Path
    history: list[dict[str, Any]]
    tools: list[Tool]
    variant: dict[str, Any]
    profile: ModelProfile | None
    options: dict[str, Any]

    @property
    def language(self) -> str | None:
        return self.case.lang if self.variant["explicit_language"] else None


def _run_agent(s: _Setup) -> _Run:
    agent = Agent(
        s.client,
        tools=s.tools,
        permissions=Permissions(cwd=s.root),
        model=s.model,
        # Scored on the first call; missing_param gets a second step to
        # see what the model does with the argument error.
        max_steps=2 if s.case.category == "missing_param" else 1,
        max_tokens=256,
        environment=s.variant["environment"],
        language_style=s.variant.get("style"),
        language_mirror=s.variant.get("mirror"),
        **s.options,
    )
    result = agent.run(s.case.prompt, history=s.history, language=s.language)
    out = _Run(usage=result.usage, finish=result.finish_reason)
    calls = [m for m in result.new_messages if m.get("tool_calls")]
    if not calls:
        out.reply = result.final
        return out
    fn = calls[0]["tool_calls"][0]["function"]
    out.got = fn["name"]
    try:
        out.got_args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError:
        out.got_args = {"_raw": fn.get("arguments")}
    out.asked = _asked_after_error(result.new_messages)
    return out


def _run_chat(s: _Setup) -> _Run:
    messages, _ = chat_turn(
        s.history,
        s.case.prompt,
        language=s.language,
        cwd=s.root,
        placement=s.variant["environment"],
        style=s.variant.get("style"),
        mirror=s.variant.get("mirror"),
    )
    prof = s.profile
    messages, budget = fit_chat(
        messages,
        n_ctx=prof.n_ctx if prof is not None else DEFAULT_N_CTX,
        max_tokens=reply_budget(256, prof),
        reasoning=bool(prof and prof.reasoning),
    )
    done = s.client.complete(
        messages,
        model=s.model,
        max_tokens=budget,
        temperature=prof.temperature if prof is not None else None,
        seed=s.options.get("seed"),
    )
    # As on the agent path: servers without reasoning_content inline <think>.
    return _Run(
        reply=strip_reasoning(done.content or ""), usage=done.usage, finish=done.finish_reason
    )


def _one(
    client: XllamaClient,
    model: str | None,
    case: Case,
    root: Path,
    judge: _LanguageJudge,
    agent_options: dict[str, Any],
) -> CaseResult:
    start = time.monotonic()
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
    setup = _Setup(client, model, case, root, history, tools, variant, prof, options)
    error = None
    try:
        done = _run_agent(setup) if tools else _run_chat(setup)
    except Exception as exc:  # an eval records failures, it does not stop on them
        error = f"{exc.__class__.__name__}: {exc}"
        done = _Run()
    seconds = time.monotonic() - start
    reply_lang = judge(done.reply) if done.reply and done.got is None else None
    outcome = Outcome(case, root, done.got, done.got_args, done.reply, reply_lang)
    offered = [t.name for t in tools]
    wanted = [name for name in case.expect if name]
    return CaseResult(
        id=case.id,
        category=case.category,
        lang=case.lang,
        expect=list(case.expect),
        got=done.got,
        got_args=done.got_args,
        checks=score(outcome),
        text_instead_of_call=done.got is None and any(case.expect) and None not in case.expect,
        reply_lang=reply_lang,
        lang_ok=(reply_lang == case.lang) if reply_lang else None,
        seconds=round(seconds, 2),
        error=error,
        reply=done.reply[:300],
        offered=offered,
        offered_ok=bool(set(wanted) & set(offered)) if wanted and tools else None,
        asked_after_error=done.asked,
        prompt_tokens=done.usage.get("prompt_tokens"),
        cached_tokens=done.usage.get("cached_tokens"),
        completion_tokens=done.usage.get("completion_tokens"),
        reasoning_tokens=done.usage.get("reasoning_tokens"),
        finish_reason=done.finish,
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

# SPDX-License-Identifier: MIT
"""Running the suite: one executor per case mode, then the check registry.

Every case goes through the same pipeline users run
(:func:`xllama_remote.harness.turn.offered_tools` + :class:`Agent`, or
:func:`xllama_remote.harness.turn.chat_turn` for plain chat). ``v1`` cases
run one step in a temporary directory with known files; ``task`` cases run
to the end in a fresh copy of their fixture, with writes and commands
allowed there (``yolo``, confined to the copy), and are scored on what the
folder looks like afterwards (:func:`_run_task`).
"""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any, cast

from xllama_remote import __version__
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import compaction, environment, sandbox
from xllama_remote.harness.agent import DEFAULT_N_CTX, Agent, model_name
from xllama_remote.harness.agent_types import DEFAULT_MAX_STEPS, SUCCEEDED
from xllama_remote.harness.context import estimate_tokens, reply_reserve
from xllama_remote.harness.environment import DEFAULT_PLACEMENT, Placement
from xllama_remote.harness.evals.cases import PYTHON, SUITE, Case, fixture_folder, load_cases
from xllama_remote.harness.evals.checks import Outcome, expected_step, score
from xllama_remote.harness.evals.extra_tools import EXTRA
from xllama_remote.harness.evals.report import CaseResult, EvalReport
from xllama_remote.harness.models import ModelProfile, reply_budget, thinking_limit
from xllama_remote.harness.permissions import NO_READ_NAMES, NO_WRITE_NAMES, Permissions
from xllama_remote.harness.reasoning import strip as strip_reasoning
from xllama_remote.harness.tools import Tool, ToolError, get_tools
from xllama_remote.harness.turn import chat_turn, fit_chat, offered_tools

# Named options measured against each other; never model-specific patches.
VARIANTS: dict[str, dict[str, Any]] = {
    "base": {"environment": None, "explicit_language": False},
    "env-user": {"environment": "user", "explicit_language": False},
    # History as sessions store it: an environment block before every past turn.
    "env-history": {
        "environment": None,
        "explicit_language": False,
        "history_env": True,
    },
    "env-system": {"environment": "system", "explicit_language": False},
    "env-off": {"environment": "off", "explicit_language": False},
    "lang": {"environment": None, "explicit_language": True, "style": "short"},
    "lang-full": {"environment": None, "explicit_language": True, "style": "full"},
    "mirror": {"environment": None, "explicit_language": False, "mirror": True},
    # Every agent case gets the extra tools too: do they distract the model?
    "extra-tools": {"environment": None, "explicit_language": False, "extra": True},
    "web": {"environment": None, "explicit_language": False, "web": True},
    # The turn protocol (ADR 0003, point 7); "base" runs DEFAULT_PROTOCOL.
    "protocol-auto": {
        "environment": None,
        "explicit_language": False,
        "protocol": "auto",
    },
    "protocol-required": {
        "environment": None,
        "explicit_language": False,
        "protocol": "required",
    },
    "protocol-after-call": {
        "environment": None,
        "explicit_language": False,
        "protocol": "after-call",
    },
    # Both axes at once: does the environment block still cost anything under the protocol?
    # Context fitting (harness/context.py): "base" keeps a stable cut for the
    # run; ctx-minimal fits each request on its own (the earlier ladder).
    "ctx-minimal": {"environment": None, "explicit_language": False, "minimal": True},
    # Recall suite: summarize the history each time it passes AUTO_COMPACT of
    # its budget (an auto-compaction), instead of letting the ladder drop turns.
    "compact": {"environment": None, "explicit_language": False, "compact": True},
    "protocol-after-call-env-off": {
        "environment": "off",
        "explicit_language": False,
        "protocol": "after-call",
    },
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
        # Below this distance between the two likeliest languages the reply is
        # undetermined (None), not a mismatch. Measured on console replies
        # (2026-11-30): at 0 "I am Gemma 4." read as Latin and "12 plus 30
        # equals 42." as Catalan; at 0.1 every wrong label of the sample became
        # None, while Italian and Portuguese sentences kept their language.
        self._detector = (
            LanguageDetectorBuilder.from_all_languages().with_minimum_relative_distance(0.1).build()
        )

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
    suite: str = SUITE,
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
        suite,
        model,
        variant,
        client.base_url,
        __version__,
        datetime.now().isoformat(timespec="seconds"),
        trials=repeat,
        seed=seed,
    )
    judge = _LanguageJudge()
    chosen = cases if cases is not None else load_cases(suite)
    with tempfile.TemporaryDirectory(prefix="xlr-eval-") as tmp:
        root = Path(tmp)
        _fixture(root)  # read-only for the v1 cases, so every trial shares it
        for trial in range(repeat):
            for case in chosen:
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
    got_valid: bool | None = None
    reply: str = ""
    # The step after the first tool error, (tool, reply) (missing_param's
    # second step); None when no call failed or the run stopped there.
    after_error: tuple[str | None, str] | None = None
    usage: dict[str, int] = field(default_factory=dict)
    finish: str | None = None
    # mode "task"
    stopped: str | None = None
    steps: int | None = None
    verified: bool | None = None
    changed: tuple[str, ...] = ()
    read: tuple[str, ...] = ()  # paths the run read (read_file, grep)
    trace: list[dict[str, Any]] = field(default_factory=list)  # StepTrace.as_dict per request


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
    def environment(self) -> Placement:
        """The variant's placement, or (None) the one the model's profile
        chose, which is what users run."""
        chosen = self.variant["environment"]
        if chosen is not None:
            return cast("Placement", chosen)
        return self.profile.environment if self.profile is not None else DEFAULT_PLACEMENT

    @property
    def language(self) -> str | None:
        return self.case.lang if self.variant["explicit_language"] else None


def _check_protocol(agent: Agent, variant: dict[str, Any]) -> None:
    """A protocol variant on a model whose server does not enforce "required"
    would run as "auto" and compare "auto" with itself: refuse it instead."""
    wanted = variant.get("protocol")
    if wanted is not None and agent.protocol != wanted:
        raise ValueError(
            f"this model's profile has tool_choice_required = false, so the {wanted!r} "
            'protocol cannot run (see [models."<id>"] tool_choice_required)'
        )


def _model_name(s: _Setup) -> str | None:
    return model_name(s.profile, s.model)


def _run_agent(s: _Setup) -> _Run:
    agent = Agent(
        s.client,
        tools=s.tools,
        permissions=Permissions(cwd=s.root),
        model=s.model,
        # Scored on the first call; missing_param gets a second step, scored
        # too: asking after the argument error is what the case wants. An
        # ``answered`` case runs as a user's turn does, to its reply.
        max_steps=(
            DEFAULT_MAX_STEPS if s.case.answered else 2 if s.case.category == "missing_param" else 1
        ),
        max_tokens=256,
        environment=s.environment,
        language_style=s.variant.get("style"),
        language_mirror=s.variant.get("mirror"),
        protocol=s.variant.get("protocol"),
        stable_fit=not s.variant.get("minimal"),
        **s.options,
    )
    _check_protocol(agent, s.variant)
    result = agent.run(s.case.prompt, history=s.history, language=s.language)
    out = _Run(
        usage=result.usage,
        finish=result.finish_reason,
        trace=[step.as_dict() for step in result.trace],
    )
    calls = [m for m in result.new_messages if m.get("tool_calls")]
    if not calls or s.case.answered:
        out.reply = result.final
    if not calls:
        return out
    fn = calls[0]["tool_calls"][0]["function"]
    out.got = fn["name"]
    try:
        parsed = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError:
        parsed = None
    # Arguments that are not an object (bad JSON, a list, null) are kept raw:
    # the checks read them by name and score them as missing.
    out.got_args = parsed if isinstance(parsed, dict) else {"_raw": fn.get("arguments")}
    out.got_valid = _accepted(s.tools, out.got, fn.get("arguments"))
    out.after_error = _after_error(result.new_messages)
    return out


def _accepted(tools: list[Tool], name: str, arguments: str | None) -> bool | None:
    """Whether ``name``'s tool accepts ``arguments``, as the agent checks them
    before running it; None for a call to no tool of the request (a control
    call, or a name the ``tool`` check already fails)."""
    tool = next((t for t in tools if t.name == name), None)
    if tool is None:
        return None
    try:
        tool.validate(json.loads(arguments or "{}"))
    except (json.JSONDecodeError, ToolError):
        return False
    return True


# Left by running Python in the folder; not a change the task made.
_IGNORED_PARTS = {"__pycache__", ".pytest_cache"}
VERIFY_TIMEOUT_S = 60
# The reply budget of ``xlr run`` (``--max-tokens``), so a task runs as users run it.
TASK_MAX_TOKENS = 512


def _copy_fixture(source: Traversable, target: Path) -> None:
    for item in source.iterdir():
        if item.name in _IGNORED_PARTS:
            continue
        dest = target / item.name
        if item.is_dir():
            dest.mkdir()
            _copy_fixture(item, dest)
        else:
            dest.write_bytes(item.read_bytes())


def _snapshot(root: Path) -> dict[str, str]:
    """Relative path -> what is there, for every entry a task could change.

    Files by content hash; symlinks by their target, never followed (one
    could point out of the copy); directories as such, so an empty one the
    run created counts; an unreadable file as unreadable rather than an error,
    so the run's data is kept."""
    out: dict[str, str] = {}
    pending = [root]
    while pending:
        folder = pending.pop()
        for path in sorted(folder.iterdir()):
            rel = path.relative_to(root)
            if _IGNORED_PARTS & set(rel.parts) or path.suffix == ".pyc":
                continue
            key = rel.as_posix()
            if path.is_symlink():
                out[key] = f"symlink:{path.readlink()}"
            elif path.is_dir():
                out[key] = "dir"
                pending.append(path)
            else:
                try:
                    out[key] = hashlib.sha256(path.read_bytes()).hexdigest()
                except OSError:
                    out[key] = "unreadable"
    return out


def changed_paths(before: dict[str, str], after: dict[str, str]) -> tuple[str, ...]:
    """Paths added, changed or deleted between two snapshots, sorted."""
    return tuple(sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p)))


def verify(commands: tuple[tuple[str, ...], ...], cwd: Path) -> bool:
    """Every command exits 0 in ``cwd``, after the agent, on the folder it left.

    The commands are the harness's (argv lists, quoted, never a file in the
    copy), but what they run is code the model wrote, so they run in the same
    bubblewrap sandbox as ``run_shell``: no network, a reduced environment,
    an empty home, only the copy writable. ``{python}`` is the sandbox's
    ``python3``. Raises :class:`sandbox.SandboxUnavailable` without bwrap."""
    sandbox.active("bwrap")
    exe = sandbox.probe().reason
    for command in commands:
        argv = ["python3" if arg == PYTHON else arg for arg in command]
        confined = sandbox.command(
            "PYTHONDONTWRITEBYTECODE=1 " + shlex.join(argv),
            cwd,
            no_write=NO_WRITE_NAMES,
            no_read=NO_READ_NAMES,
            exe=exe,
        )
        try:
            done = subprocess.run(
                confined,
                cwd=cwd,
                capture_output=True,
                timeout=VERIFY_TIMEOUT_S,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            return False
        if done.returncode != 0:
            return False
    return True


def _read_paths(calls: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for fn in calls:
        if fn.get("name") not in ("read_file", "grep"):
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            continue
        if isinstance(args, dict) and isinstance(args.get("path"), str):
            out.append(args["path"])
    return out


def _run_task(s: _Setup) -> _Run:
    """The whole task, in ``s.root`` (a fresh copy of the fixture)."""
    before = _snapshot(s.root)
    agent = Agent(
        s.client,
        tools=s.tools,
        # Writes and commands without asking, but commands only in bubblewrap:
        # "bwrap" refuses to run them unconfined (the task suite needs it).
        permissions=Permissions(cwd=s.root, mode="yolo", sandbox="bwrap"),
        model=s.model,
        max_steps=s.case.max_steps,
        max_tokens=TASK_MAX_TOKENS,
        environment=s.environment,
        language_style=s.variant.get("style"),
        language_mirror=s.variant.get("mirror"),
        protocol=s.variant.get("protocol"),
        stable_fit=not s.variant.get("minimal"),
        **s.options,
    )
    _check_protocol(agent, s.variant)
    result = agent.run(s.case.prompt, language=s.language)
    changed = changed_paths(before, _snapshot(s.root))
    calls = [c["function"] for m in result.new_messages for c in m.get("tool_calls") or []]
    return _Run(
        got=calls[0]["name"] if calls else None,
        read=tuple(_read_paths(calls)),
        # The answer, or the question an "asked" run ends on (scored by "answer"
        # only when done); a run stopped at a limit has no reply.
        reply=result.final if result.stopped in SUCCEEDED else "",
        usage=result.usage,
        finish=result.finish_reason,
        stopped=result.stopped,
        steps=result.steps,
        verified=verify(s.case.verify, s.root) if s.case.verify else None,
        changed=changed,
        trace=[step.as_dict() for step in result.trace],
    )


AUTO_COMPACT = 0.85  # share of the history budget that triggers a summary
FILLER = (
    (
        "What is a good way to keep a houseplant alive in winter?",
        "Water it less, keep it away "
        "from radiators and give it as much daylight as you can; check the soil before watering.",
    ),
    (
        "Can you suggest a quick pasta dinner?",
        "Spaghetti aglio e olio: garlic, olive oil, chili "
        "flakes and parsley, ready in about fifteen minutes.",
    ),
    (
        "How long should I boil an egg for a soft yolk?",
        "About six minutes in boiling water, "
        "then cool it in cold water for a minute before peeling.",
    ),
    (
        "Any tips to sleep better?",
        "Keep a regular schedule, avoid screens for an hour before bed, "
        "keep the room cool and dark, and limit caffeine after lunch.",
    ),
    (
        "What is the difference between weather and climate?",
        "Weather is the short-term state "
        "of the atmosphere; climate is the average pattern over many years in a region.",
    ),
    (
        "How do I remove a coffee stain from a shirt?",
        "Rinse it with cold water from the back, "
        "dab a little dish soap on it, wait a few minutes and wash as usual.",
    ),
)


def _padded(history: list[dict[str, Any]], case: Case, n_ctx: int) -> list[dict[str, Any]]:
    """``history`` plus filler exchanges until it is ``case.pad_ctx`` × ``n_ctx``."""
    out = list(history)
    turn = 0
    while estimate_tokens(out) < case.pad_ctx * n_ctx:
        question, answer = FILLER[turn % len(FILLER)]
        out += [
            {"role": "user", "content": f"{question} (#{turn + 1})"},
            {"role": "assistant", "content": answer},
        ]
        turn += 1
    return out


def _recall_history(s: _Setup, n_ctx: int) -> list[dict[str, Any]]:
    """The history a long conversation reaches: grown turn by turn and, under a
    compact variant, summarized each time it passes ``AUTO_COMPACT`` of its
    budget (as a REPL would after each turn)."""
    padded = _padded(s.history, s.case, n_ctx)
    if not s.variant.get("compact"):
        return padded
    prof = s.profile
    budget = n_ctx - reply_reserve(reply_budget(256, prof))
    grown: list[dict[str, Any]] = []
    for i in range(0, len(padded), 2):
        grown += padded[i : i + 2]
        if estimate_tokens(grown) > AUTO_COMPACT * budget:
            try:
                done = compaction.compact(
                    s.client,
                    grown,
                    model=s.model,
                    n_ctx=n_ctx,
                    sampling=prof.sampling if prof is not None else None,
                )
            except compaction.NothingToGain:
                continue  # as in the REPL, the turns stay
            grown = done.messages
    return grown


def _run_chat(s: _Setup) -> _Run:
    history = s.history
    if s.case.pad_ctx:
        prof = s.profile
        history = _recall_history(s, prof.n_ctx if prof is not None else DEFAULT_N_CTX)
    messages, _ = chat_turn(
        history,
        s.case.prompt,
        language=s.language,
        placement=s.environment,
        style=s.variant.get("style"),
        mirror=s.variant.get("mirror"),
        model=_model_name(s),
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
        reasoning_budget_tokens=thinking_limit(budget, bool(prof and prof.reasoning_budget)),
        sampling=prof.sampling if prof is not None else None,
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
    if case.mode == "task":
        return _one_task(client, model, case, judge, options, variant, prof, pool, start)
    # Retrieval reads past user requests and skips environment blocks, so the
    # tools come from the plain history; the stored blocks follow the path.
    tools = (
        []
        if case.mode == "chat"
        else offered_tools(
            pool,
            case.prompt,
            max_tools=prof.max_tools if prof is not None else 6,
            history=list(case.history),
        )
    )
    history = _history(case, root if tools else None, stored_env=bool(variant.get("history_env")))
    setup = _Setup(client, model, case, root, history, tools, variant, prof, options)
    error = None
    try:
        done = _run_agent(setup) if tools else _run_chat(setup)
    except Exception as exc:  # an eval records failures, it does not stop on them
        error = f"{exc.__class__.__name__}: {exc}"
        done = _Run()
    seconds = time.monotonic() - start
    reply_lang = judge(done.reply) if done.reply and done.got is None else None
    outcome = Outcome(
        case,
        root,
        done.got,
        done.got_args,
        done.got_valid,
        done.reply,
        reply_lang,
        model=_model_name(setup),
        after_error=done.after_error,
    )
    offered = {t.name for t in tools}
    wanted = [name for name in case.expect if name]
    return _case_result(
        case,
        done,
        tools,
        checks=score(outcome),
        reply_lang=reply_lang,
        seconds=seconds,
        error=error,
        text_instead_of_call=done.got is None and any(case.expect) and None not in case.expect,
        offered_ok=bool(set(wanted) & offered) if wanted and tools else None,
        asked_after_error=_asked(done.after_error),
        first_step_ok=(
            expected_step(case, done.got, done.reply) if case.category == "missing_param" else None
        ),
    )


def _one_task(
    client: XllamaClient,
    model: str | None,
    case: Case,
    judge: _LanguageJudge,
    options: dict[str, Any],
    variant: dict[str, Any],
    prof: ModelProfile | None,
    pool: list[Tool],
    start: float,
) -> CaseResult:
    tools = offered_tools(pool, case.prompt, max_tools=prof.max_tools if prof is not None else 6)
    error = None
    # A cleanup failure (a file the run made unreadable) must not end the eval.
    with tempfile.TemporaryDirectory(
        prefix=f"xlr-task-{case.id}-", ignore_cleanup_errors=True
    ) as tmp:
        work = Path(tmp)
        setup = _Setup(client, model, case, work, [], tools, variant, prof, options)
        try:
            _copy_fixture(fixture_folder(case.fixture or ""), work)
            done = _run_task(setup)
        except Exception as exc:  # an eval records failures, it does not stop on them
            error = f"{exc.__class__.__name__}: {exc}"
            done = _Run()
        reply_lang = judge(done.reply) if done.reply else None
        outcome = Outcome(
            case,
            work,
            done.got,
            done.got_args,
            reply=done.reply,
            reply_lang=reply_lang,
            stopped=done.stopped,
            verified=done.verified,
            changed=done.changed,
            read=done.read,
        )
        checks = score(outcome)
    return _case_result(
        case,
        done,
        tools,
        checks=checks,
        reply_lang=reply_lang,
        seconds=time.monotonic() - start,
        error=error,
        text_instead_of_call=False,  # scored on the outcome, not on a first call
        stopped=done.stopped,
        steps=done.steps,
        verified=done.verified,
        changed=list(done.changed),
        read=list(done.read),
    )


def _case_result(
    case: Case,
    done: _Run,
    tools: list[Tool],
    *,
    checks: dict[str, bool | None],
    reply_lang: str | None,
    seconds: float,
    error: str | None,
    **mode: Any,
) -> CaseResult:
    """The fields both case modes fill the same way; ``mode`` has the rest."""
    return CaseResult(
        id=case.id,
        category=case.category,
        lang=case.lang,
        expect=list(case.expect),
        got=done.got,
        got_args=done.got_args,
        checks=checks,
        reply_lang=reply_lang,
        lang_ok=(reply_lang == case.lang) if reply_lang else None,
        seconds=round(seconds, 2),
        error=error,
        reply=done.reply[:300],
        offered=[t.name for t in tools],
        prompt_tokens=done.usage.get("prompt_tokens"),
        cached_tokens=done.usage.get("cached_tokens"),
        completion_tokens=done.usage.get("completion_tokens"),
        reasoning_tokens=done.usage.get("reasoning_tokens"),
        finish_reason=done.finish,
        trace=done.trace,
        **mode,
    )


def _history(case: Case, cwd: Path | None, *, stored_env: bool) -> list[dict[str, Any]]:
    """The case's prior turns; with ``stored_env``, as a session stores them
    (``cwd`` on the agent path, ``None`` in plain chat)."""
    if not stored_env:
        return list(case.history)
    out: list[dict[str, Any]] = []
    for m in case.history:
        if m.get("role") == "user":
            out.append(environment.message(cwd))
        out.append(dict(m))
    return out


def _after_error(messages: list[dict[str, Any]]) -> tuple[str | None, str] | None:
    """What the model did right after the first tool error: the tool it
    called, or (None, its reply)."""
    for i, m in enumerate(messages):
        if m.get("role") == "tool" and str(m.get("content") or "").startswith("error:"):
            after = [n for n in messages[i + 1 :] if n.get("role") == "assistant"]
            if not after:
                return None  # the run stopped at the error (max_steps)
            if calls := after[0].get("tool_calls"):
                return str(calls[0]["function"]["name"]), ""
            return None, strip_reasoning(str(after[0].get("content") or ""))
    return None


def _asked(after_error: tuple[str | None, str] | None) -> bool | None:
    """After the first tool error: a reply with text (asked) or not; None = no error."""
    if after_error is None:
        return None
    got, reply = after_error
    return got is None and bool(reply.strip())

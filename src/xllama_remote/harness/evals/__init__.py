# SPDX-License-Identifier: MIT
"""Tool-use eval suite for any model behind any backend.

Cases (``cases/v1/*.jsonl``) follow BFCL v4's categories: ``single`` (one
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
the same pipeline users run (``runner``).

Metrics: tool accuracy, argument accuracy, retrieval recall (an expected
tool was among those offered), "text instead of an expected
call" (the hallucinated-action failure, measured here instead of patched
at runtime), reply-language match (``pip install xllama-remote[eval]`` for
Lingua) and latency.

The ``task`` suite (``xlr model eval --suite task``) runs multi-step tasks
(``fix``, ``change``, ``inspect``) to the end in a fresh copy of a fixture
project (``fixtures/``) and scores the outcome: the harness's verify
commands pass, only the allowed files changed, the run finished with an
answer, and an inspect answer has the facts asked for.

Layout: ``cases`` (schema, loader, ``cases/<suite>/<category>.jsonl``),
``checks`` (the check registry a case is scored on), ``runner`` (one
executor per case mode), ``report`` (results, summary, save, compare).
A new check is one entry in ``checks.CHECKS`` plus its cases. A change to
a suite's cases or scoring bumps its revision (``cases.REVISIONS``): the
report's ``suite_version`` says which, and ``compare`` refuses two versions.
"""

from xllama_remote.harness.evals.cases import (
    CATEGORIES,
    SUITE,
    SUITES,
    TASK_CATEGORIES,
    Case,
    load_cases,
    version,
)
from xllama_remote.harness.evals.checks import CHECKS, Check, Outcome, passed
from xllama_remote.harness.evals.report import (
    SHOWN,
    SHOWN_BY_SUITE,
    CaseResult,
    EvalReport,
    IncomparableReports,
    check_comparable,
    compare,
    save,
)
from xllama_remote.harness.evals.runner import VARIANTS, run

__all__ = [
    "CATEGORIES",
    "CHECKS",
    "SHOWN",
    "SHOWN_BY_SUITE",
    "SUITE",
    "SUITES",
    "TASK_CATEGORIES",
    "VARIANTS",
    "Case",
    "CaseResult",
    "Check",
    "EvalReport",
    "IncomparableReports",
    "Outcome",
    "check_comparable",
    "compare",
    "load_cases",
    "passed",
    "run",
    "save",
    "version",
]

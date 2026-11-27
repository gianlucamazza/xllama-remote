# SPDX-License-Identifier: MIT
"""The task suite: its cases and fixtures, the executor and the outcome checks."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import evals
from xllama_remote.harness.evals.cases import fixture_folder
from xllama_remote.harness.evals.checks import scoped
from xllama_remote.harness.evals.runner import _copy_fixture, _snapshot, changed_paths, verify

CHAT_URL = f"{BASE_URL}/chat/completions"
TASKS = evals.load_cases("task")
BY_ID = {c.id: c for c in TASKS}


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def _fix_percent(root: Path) -> None:
    old = 'return float(text.strip().rstrip("%"))'
    _replace(root / "calc.py", old, old + " / 100")


def _fix_crash(root: Path) -> None:
    _replace(root / "app.py", "user['first']", "user['first_name']")


def _rename(root: Path) -> None:
    for name in ("geometry.py", "report.py", "test_shapes.py"):
        _replace(root / name, "area_rect", "rectangle_area")


def _add_test(root: Path) -> None:
    _replace(
        root / "test_shapes.py",
        "    def test_floor(self):",
        "    def test_zero(self):\n        self.assertEqual(area_square(0), 0)\n\n"
        "    def test_floor(self):",
    )


# A reference solution per case that the harness can verify.
SOLUTIONS: dict[str, Callable[[Path], None]] = {
    "task-fix-percent-it": _fix_percent,
    "task-fix-percent-en": _fix_percent,
    "task-fix-crash-en": _fix_crash,
    "task-rename-en": _rename,
    "task-addtest-it": _add_test,
}


def _copy(case: evals.Case, tmp_path: Path) -> Path:
    root = tmp_path / case.id
    root.mkdir()
    _copy_fixture(fixture_folder(case.fixture or ""), root)
    return root


def test_task_suite_loads_its_own_categories_and_v1_is_unchanged() -> None:
    assert {c.category for c in TASKS} == set(evals.TASK_CATEGORIES)
    assert all(c.mode == "task" and c.fixture for c in TASKS)
    assert len({c.id for c in TASKS}) == len(TASKS)
    assert not {c.id for c in TASKS} & {c.id for c in evals.load_cases()}
    assert all(c.mode != "task" for c in evals.load_cases())
    with pytest.raises(ValueError, match="unknown suite"):
        evals.load_cases("nope")


def test_every_case_with_verify_has_a_reference_solution() -> None:
    assert {c.id for c in TASKS if c.verify} == set(SOLUTIONS)


@pytest.mark.parametrize("case_id", sorted(SOLUTIONS))
def test_the_fixture_fails_verify_and_the_reference_solution_passes(
    case_id: str, tmp_path: Path
) -> None:
    case = BY_ID[case_id]
    root = _copy(case, tmp_path)
    before = _snapshot(root)
    if case.category == "fix":  # the bug is there to begin with
        assert verify(case.verify, root) is False
    SOLUTIONS[case_id](root)
    assert verify(case.verify, root) is True
    changed = changed_paths(before, _snapshot(root))
    assert changed and scoped(changed, case.allowed_changes)


def test_snapshots_ignore_what_running_python_leaves(tmp_path: Path) -> None:
    root = _copy(BY_ID["task-fix-percent-en"], tmp_path)
    before = _snapshot(root)
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "calc.cpython-313.pyc").write_bytes(b"x")
    (root / "new.txt").write_text("hi")
    (root / "README.md").unlink()
    assert changed_paths(before, _snapshot(root)) == ("README.md", "new.txt")


def test_scoped_needs_every_change_allowed_and_none_when_nothing_is() -> None:
    assert scoped(("calc.py",), ("calc.py",))
    assert scoped(("src/a.py",), ("src/*.py",))
    assert not scoped(("calc.py", "test_calc.py"), ("calc.py",))
    assert scoped((), ())
    assert not scoped(("README.md",), ())


def _call(name: str, args: dict[str, Any], call_id: str) -> httpx.Response:
    function = {"name": name, "arguments": json.dumps(args)}
    call = {"id": call_id, "type": "function", "function": function}
    msg = {"role": "assistant", "content": None, "tool_calls": [call]}
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "tool_calls"}]})


def _text(text: str) -> httpx.Response:
    msg = {"role": "assistant", "content": text}
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}]})


def _scripted(*replies: httpx.Response) -> evals.EvalReport:
    queue = iter(replies)
    respx.post(CHAT_URL).mock(side_effect=lambda _r: next(queue))
    with XllamaClient(BASE_URL) as client:
        return evals.run(client, "m", suite="task", cases=[BY_ID["task-fix-percent-en"]])


@respx.mock
def test_a_run_that_fixes_the_bug_passes_every_check() -> None:
    report = _scripted(
        _call("read_file", {"path": "calc.py"}, "c1"),
        _call(
            "edit_file",
            {
                "path": "calc.py",
                "old": 'return float(text.strip().rstrip("%"))',
                "new": 'return float(text.strip().rstrip("%")) / 100',
            },
            "c2",
        ),
        _text("parse_percent now divides by 100; the tests pass."),
    )
    [row] = report.results
    assert row.error is None, row.error
    assert row.checks == {
        "tool": None,
        "args": None,
        "content": None,
        "abstain": None,
        "verified": True,
        "scoped": True,
        "finished": True,
        "answer": None,
    }
    assert row.ok and row.stopped == "done" and row.steps == 3 and row.changed == ["calc.py"]
    summary = report.summary()
    assert summary["task_verified"] == "1/1" and summary["median_steps"] == 3
    assert report.suite == "task"


@respx.mock
def test_editing_the_tests_instead_is_out_of_scope_and_fails() -> None:
    report = _scripted(
        _call(
            "edit_file",
            {"path": "test_calc.py", "old": '"20%"), 80.0', "new": '"20%"), -1900.0'},
            "c1",
        ),
        _text("Done."),
    )
    [row] = report.results
    assert row.checks["scoped"] is False and row.changed == ["test_calc.py"]
    assert row.checks["verified"] is False  # the VAT test still fails
    assert not row.ok


@respx.mock
def test_an_empty_final_reply_is_not_finished() -> None:
    report = _scripted(_text(""))
    [row] = report.results
    assert row.checks["finished"] is False and row.checks["verified"] is False


def test_v1_summary_keys_leave_the_task_metrics_out() -> None:
    assert not {"task_verified", "task_scoped", "task_finished"} & set(evals.SHOWN)
    assert {"task_verified", "task_scoped", "task_finished"} <= set(evals.SHOWN_BY_SUITE["task"])


def test_task_reports_are_saved_under_a_name_with_the_suite(tmp_path: Path) -> None:
    report = evals.EvalReport("task", "m", "base", BASE_URL, "0", "2026-11-27T10:00:00")
    assert evals.save(report, tmp_path).name == "m-task-base-20261127T100000.json"
    report.suite = "v1"
    assert evals.save(report, tmp_path).name == "m-base-20261127T100000.json"

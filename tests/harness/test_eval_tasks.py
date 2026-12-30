# SPDX-License-Identifier: MIT
"""The task suite: its cases and fixtures, the executor and the outcome checks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from tests.conftest import BASE_URL, needs
from xllama_remote.api.atomic import POSIX_MODES
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import evals, sandbox
from xllama_remote.harness.evals import runner
from xllama_remote.harness.evals.cases import PYTHON, fixture_folder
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


def unconfined(commands: tuple[tuple[str, ...], ...], cwd: Path) -> bool:
    """The case's verify commands without the sandbox: checks what the cases
    mean on any machine (CI has no bubblewrap); ``verify`` itself is tested
    confined below, where bwrap runs."""
    for command in commands:
        argv = [sys.executable if a == PYTHON else a for a in command]
        if subprocess.run(argv, cwd=cwd, capture_output=True, timeout=60).returncode:
            return False
    return True


live = needs(sandbox.probe().available, sandbox.probe().reason, required_by="XLR_REQUIRE_SANDBOX")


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
    assert unconfined(case.verify, root) is False  # nothing is done yet
    SOLUTIONS[case_id](root)
    assert unconfined(case.verify, root) is True
    changed = changed_paths(before, _snapshot(root))
    assert changed and scoped(changed, case.allowed_changes)


def test_the_addtest_check_wants_a_test_that_catches_a_wrong_zero(tmp_path: Path) -> None:
    case = BY_ID["task-addtest-it"]
    root = _copy(case, tmp_path)
    # A fourth test that does not exercise area_square(0) is not enough.
    _replace(
        root / "test_shapes.py",
        "    def test_floor(self):",
        "    def test_one(self):\n        self.assertEqual(area_square(1), 1)\n\n"
        "    def test_floor(self):",
    )
    assert unconfined(case.verify, root) is False
    # Written another way than area_square(0), it still counts.
    _replace(root / "test_shapes.py", "area_square(1), 1)", "area_square(side=0), 0)")
    assert unconfined(case.verify, root) is True


@live
def test_verify_runs_confined_and_sees_only_the_copy(tmp_path: Path) -> None:
    root = _copy(BY_ID["task-fix-percent-en"], tmp_path)
    assert verify(BY_ID["task-fix-percent-en"].verify, root) is False
    _fix_percent(root)
    assert verify(BY_ID["task-fix-percent-en"].verify, root) is True
    home = str(Path.home())
    peek = ((PYTHON, "-c", f"import os, sys; sys.exit(0 if os.listdir({home!r}) else 1)"),)
    assert verify(peek, root) is False  # an empty home inside the sandbox
    net = ((PYTHON, "-c", "import socket; socket.create_connection(('1.1.1.1', 53), 2)"),)
    assert verify(net, root) is False  # no network


def test_without_bubblewrap_a_task_fails_with_the_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    with pytest.raises(sandbox.SandboxUnavailable):
        verify(((PYTHON, "-c", "pass"),), tmp_path)


def test_snapshots_ignore_what_running_python_leaves(tmp_path: Path) -> None:
    root = _copy(BY_ID["task-fix-percent-en"], tmp_path)
    before = _snapshot(root)
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "calc.cpython-313.pyc").write_bytes(b"x")
    (root / "new.txt").write_text("hi")
    (root / "README.md").unlink()
    assert changed_paths(before, _snapshot(root)) == ("README.md", "new.txt")


def test_snapshots_see_links_and_folders_without_following_them(tmp_path: Path) -> None:
    root = _copy(BY_ID["task-fix-percent-en"], tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    before = _snapshot(root)
    (root / "empty").mkdir()
    (root / "link.txt").symlink_to(outside)
    if POSIX_MODES:
        (root / "calc.py").chmod(0)
    try:
        after = _snapshot(root)
    finally:
        (root / "calc.py").chmod(0o644)
    # The target as the OS reads it back (Windows adds its \\?\ prefix).
    link = os.readlink(root / "link.txt")
    assert after["link.txt"] == f"symlink:{link}" and after["empty"] == "dir"
    if POSIX_MODES:  # a mode of 0 is a read-only flag on Windows: still readable
        assert after["calc.py"] == "unreadable"
        assert changed_paths(before, after) == ("calc.py", "empty", "link.txt")
    else:
        assert changed_paths(before, after) == ("empty", "link.txt")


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


def _scripted(
    *replies: httpx.Response, case_id: str = "task-fix-percent-en", variant: str = "base"
) -> evals.EvalReport:
    queue = iter(replies)
    respx.post(CHAT_URL).mock(side_effect=lambda _r: next(queue))
    with XllamaClient(BASE_URL) as client:
        return evals.run(client, "m", suite="task", cases=[BY_ID[case_id]], variant=variant)


@pytest.fixture(autouse=True)
def _verify_anywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """The executor's flow on any machine; the sandboxed verify is tested above."""
    monkeypatch.setattr(runner, "verify", unconfined)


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
        "terms": None,
        "valid": None,
        "content": None,
        "abstain": None,
        "asks": None,
        "absent": None,
        "brief": None,
        "language": None,
        "verified": True,
        "scoped": True,
        "finished": True,
        "answer": None,
        "looked": None,
    }
    assert row.ok and row.stopped == "done" and row.steps == 3 and row.changed == ["calc.py"]
    summary = report.summary()
    assert summary["task_verified"] == "1/1" and summary["median_steps"] == 3
    assert [s["tool_calls"] for s in row.trace] == [1, 1, 0]
    assert summary["empty_steps"] == "0/3"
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
    assert report.summary()["empty_steps"] == "1/1 (stop 1)"


@respx.mock
def test_an_inspect_answer_needs_a_file_read_not_a_guess() -> None:
    guess = _scripted(_text("Run it with python3 -m unittest."), case_id="task-inspect-shapes-en")
    [row] = guess.results
    assert row.checks["answer"] is True and row.checks["looked"] is False and not row.ok
    looked = _scripted(
        _call("read_file", {"path": "report.py"}, "c1"),
        _text("It sums the floor area of the rooms; run python3 -m unittest."),
        case_id="task-inspect-shapes-en",
    )
    assert looked.results[0].checks["looked"] is True and looked.results[0].ok


@respx.mock
def test_a_question_is_kept_in_the_row_but_is_not_an_answer() -> None:
    # The row keeps what an "asked" run asked, so a report shows it; a
    # question that happens to hold the facts still does not pass "answer".
    question = "It sums the floor area of the rooms; run python3 -m unittest?"
    report = _scripted(
        _call("read_file", {"path": "report.py"}, "c1"),
        _call("ask_user", {"question": question}, "c2"),
        case_id="task-inspect-shapes-en",
        variant="protocol-required",
    )
    [row] = report.results
    assert row.error is None, row.error
    assert row.stopped == "asked" and row.reply == question
    assert row.checks["answer"] is False and row.checks["finished"] is False
    assert not row.ok


def test_looked_accepts_absolute_paths_inside_the_copy_only(tmp_path: Path) -> None:
    from xllama_remote.harness.evals.checks import in_root

    (tmp_path / "report.py").write_text("")
    assert in_root(str(tmp_path / "report.py"), tmp_path) == "report.py"
    assert in_root("./report.py", tmp_path) == "report.py"
    assert in_root("/etc/report.py", tmp_path) == "/etc/report.py"


def test_v1_summary_keys_leave_the_task_metrics_out() -> None:
    assert not {"task_verified", "task_scoped", "task_finished"} & set(evals.SHOWN)
    assert {"task_verified", "task_scoped", "task_finished"} <= set(evals.SHOWN_BY_SUITE["task"])
    v1 = evals.EvalReport("v1", "m", "base", BASE_URL, "0", "2026-11-27T10:00:00").summary()
    assert not {"task_verified", "task_scoped", "task_finished", "median_steps"} & set(v1)


def test_task_reports_are_saved_under_a_name_with_the_suite(tmp_path: Path) -> None:
    report = evals.EvalReport("task", "m", "base", BASE_URL, "0", "2026-11-27T10:00:00")
    assert evals.save(report, tmp_path).name == "m-task-base-20261127T100000.json"
    report.suite = "v1"
    assert evals.save(report, tmp_path).name == "m-base-20261127T100000.json"

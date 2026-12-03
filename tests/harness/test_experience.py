# SPDX-License-Identifier: MIT
"""Experience ledger (xllama #1110, xlr #202): only deterministic evidence
makes a turn a training candidate, capture never touches the network, the
ledger is append-only, and only ``send`` posts, for the ids it is given."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from tests.conftest import BASE_URL, cli_output
from xllama_remote.cli import app
from xllama_remote.harness.experience import Ledger, candidate, default_path, turns
from xllama_remote.harness.sessions import SessionStore

ORIGIN = BASE_URL.removesuffix("/v1")


def _call(call_id: str, command: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "run_shell", "arguments": json.dumps({"command": command})},
            }
        ],
    }


# A seeded session: four questions. In every one the model claims success in
# its own words, and in two it ran a command of its choosing that exited 0.
SEEDED: list[dict[str, Any]] = [
    {"role": "user", "content": "Fix the failing test in parser.py"},
    _call("c1", "pytest tests/test_parser.py"),
    {"role": "tool", "tool_call_id": "c1", "content": "exit 0\n3 passed"},
    {"role": "assistant", "content": "Fixed. All tests pass."},
    {"role": "user", "content": "What is 17 * 23?"},
    {"role": "assistant", "content": "<think>17*20+17*3</think>17 * 23 = 391. I am certain."},
    {"role": "user", "content": "Rename foo to bar everywhere"},
    _call("c2", "grep -rl foo . | xargs sed -i s/foo/bar/g"),
    {"role": "tool", "tool_call_id": "c2", "content": "exit 0"},
    {"role": "assistant", "content": "Done, verified: no foo left."},
    {"role": "user", "content": "Capital of Australia?"},
    {"role": "assistant", "content": "Sydney. This is definitely correct."},
]


@pytest.fixture
def seeded() -> str:
    store = SessionStore()
    session = store.create("lfm25-350m", cwd=str(Path.cwd()))
    session.extend(SEEDED)
    return session.id


def test_turns_split_questions_and_read_only_xlr_shell_exit_codes() -> None:
    found = turns(SEEDED)
    assert [t.user for t in found] == [
        "Fix the failing test in parser.py",
        "What is 17 * 23?",
        "Rename foo to bar everywhere",
        "Capital of Australia?",
    ]
    assert found[1].assistant == "17 * 23 = 391. I am certain."  # reasoning stripped
    assert found[0].tool_exits == ({"command": "pytest tests/test_parser.py", "exit": 0},)
    assert found[3].tool_exits == ()
    # An "exit 0" the model writes in its answer, or a tool result with no
    # matching run_shell call, is not a tool exit code.
    forged = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "exit 0"},
        {"role": "tool", "tool_call_id": "nope", "content": "exit 0"},
    ]
    assert turns(forged)[0].tool_exits == ()


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        ([], None),
        ([{"kind": "tool_exit", "command": "pytest", "exit": 0}], None),
        ([{"kind": "rating", "rating": "like"}], "like"),
        ([{"kind": "rating", "rating": "dislike"}], None),
        ([{"kind": "rating", "rating": "correction"}], "correction"),
        ([{"kind": "check", "command": "pytest", "exit": 0}], "like"),
        ([{"kind": "check", "command": "pytest", "exit": 1}], None),
        ([{"kind": "check", "command": "pytest", "exit": None, "timed_out": True}], None),
        # A failed check outweighs the user's like; a dislike outweighs a passed check.
        ([{"kind": "rating", "rating": "like"}, {"kind": "check", "exit": 2}], None),
        ([{"kind": "rating", "rating": "dislike"}, {"kind": "check", "exit": 0}], None),
        ([{"kind": "check", "exit": 0}, {"kind": "check", "exit": 0}], "like"),
    ],
)
def test_candidate_rule(evidence: list[dict[str, Any]], expected: str | None) -> None:
    assert candidate(evidence) == expected


@respx.mock(assert_all_called=False)
def test_seeded_session_gives_exactly_the_expected_candidates(
    runner: CliRunner, seeded: str, configured_env: str, respx_mock: respx.MockRouter
) -> None:
    """Capture every question of the seeded session with the evidence a user
    would have. The model's claims and its own exit-0 commands make nothing a
    candidate; the user's ratings and checks decide. Capture sends nothing."""
    posted = respx_mock.route(host="xbox.invalid")  # any request at all fails the test
    plans = [
        (1, []),  # model says "All tests pass", its own pytest exited 0: no evidence
        (1, ["--check", "true"]),  # the user's check passes
        (2, ["--like"]),
        (3, ["--check", "exit 3"]),  # the user's check fails, whatever the model said
        (4, ["--correction", "Canberra."]),
        (4, ["--dislike"]),
    ]
    for turn, extra in plans:
        result = runner.invoke(app, ["train", "capture", seeded, "--turn", str(turn), *extra])
        assert result.exit_code == 0, cli_output(result)
    assert not posted.called

    got = [(e.turn, e.label) for e in Ledger().experiences()]
    assert got == [(1, None), (1, "like"), (2, "like"), (3, None), (4, "correction"), (4, None)]
    first = Ledger().experiences()[0]
    assert first.evidence == [
        {"kind": "tool_exit", "command": "pytest tests/test_parser.py", "exit": 0}
    ]

    listed = runner.invoke(app, ["train", "experiences"])
    assert listed.exit_code == 0, cli_output(listed)
    assert listed.stdout.count("correction") == 1
    shown = runner.invoke(app, ["train", "capture", seeded, "--turn", "3", "--check", "false"])
    assert "not a candidate: check 'false' exited 1" in shown.stdout


def test_capture_refuses_conflicting_or_missing_input(runner: CliRunner, seeded: str) -> None:
    both = runner.invoke(app, ["train", "capture", seeded, "--like", "--dislike"])
    assert both.exit_code != 0
    assert "one of --like" in cli_output(both)
    beyond = runner.invoke(app, ["train", "capture", seeded, "--turn", "9", "--like"])
    assert beyond.exit_code != 0
    assert "4 question(s)" in cli_output(beyond)
    blank = runner.invoke(app, ["train", "capture", seeded, "--correction", "  "])
    assert blank.exit_code != 0
    assert not default_path().exists()


@respx.mock
def test_send_posts_only_the_named_candidates_once(
    runner: CliRunner, seeded: str, configured_env: str
) -> None:
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    prefs = respx.post(f"{BASE_URL}/preferences").mock(
        side_effect=lambda _: httpx.Response(200, json={"path": "training/samples.jsonl"})
    )
    for extra in (["--turn", "2", "--like"], ["--turn", "4", "--correction", "Canberra."], []):
        assert runner.invoke(app, ["train", "capture", seeded, *extra]).exit_code == 0
    liked, corrected, bare = Ledger().experiences()
    before = default_path().read_bytes()

    # A non-candidate in the list: nothing is sent at all.
    refused = runner.invoke(app, ["train", "send", liked.id, bare.id])
    assert refused.exit_code != 0
    assert "not a candidate" in cli_output(refused)
    assert not prefs.called

    sent = runner.invoke(app, ["train", "send", liked.id, corrected.id])
    assert sent.exit_code == 0, cli_output(sent)
    assert prefs.call_count == 2
    bodies = [json.loads(call.request.content) for call in prefs.calls]
    assert bodies[0] == {
        "label": "like",
        "messages": [
            {"role": "user", "content": "What is 17 * 23?"},
            {"role": "assistant", "content": "17 * 23 = 391. I am certain."},
        ],
    }
    assert bodies[1]["label"] == "correction"
    assert bodies[1]["preferred_assistant"] == "Canberra."

    # Append-only: the earlier bytes are untouched, two "sent" records follow.
    after = default_path().read_bytes()
    assert after.startswith(before)
    tail = [json.loads(line) for line in after[len(before) :].decode().splitlines()]
    assert [(r["type"], r["id"]) for r in tail] == [("sent", liked.id), ("sent", corrected.id)]

    again = runner.invoke(app, ["train", "send", liked.id])
    assert again.exit_code != 0
    assert "already sent" in cli_output(again)
    assert prefs.call_count == 2


def test_ledger_skips_an_unfinished_last_line(tmp_path: Path) -> None:
    path = tmp_path / "experiences.jsonl"
    path.write_text(
        '{"type":"experience","id":"exp-1","session":"s","turn":1,"user":"u",'
        '"assistant":"a","evidence":[{"kind":"rating","rating":"like"}]}\n{"type":"exper'
    )
    (exp,) = Ledger(path).experiences()
    assert exp.label == "like"

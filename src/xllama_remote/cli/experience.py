# SPDX-License-Identifier: MIT
"""``xlr train capture|experiences|send``: the experience ledger.

Capture is local: it reads a saved session, runs the user's checks, and
appends a record. Only ``send`` talks to the console, for the ids it is given.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Annotated, Any

import typer

from xllama_remote.api.errors import XlrError
from xllama_remote.cli.state import JsonOpt, fail, state
from xllama_remote.harness import procs
from xllama_remote.harness.experience import OUTPUT_TAIL, Experience, Ledger, Turn, turns
from xllama_remote.harness.sessions import SessionStore
from xllama_remote.ui import output

CHECK_TIMEOUT_S = 600.0
COMPACTED = "[compacted question]"


def register(train_app: typer.Typer) -> None:
    train_app.command("capture")(capture)
    train_app.command("experiences")(experiences)
    train_app.command("send")(send)


def _run_check(command: str, cwd: Path) -> dict[str, Any]:
    try:
        proc = procs.run(command, shell=True, cwd=cwd, timeout=CHECK_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"kind": "check", "command": command, "exit": None, "timed_out": True}
    except OSError as exc:
        raise XlrError(f"Cannot run check {command!r}: {exc}") from exc
    out = (proc.stdout + proc.stderr).strip()
    return {
        "kind": "check",
        "command": command,
        "exit": proc.returncode,
        "output": out[-OUTPUT_TAIL:],
    }


def _why_not(exp: Experience) -> str:
    for e in exp.evidence:
        if e.get("kind") == "check" and e.get("exit") != 0:
            result = "timed out" if e.get("timed_out") else f"exited {e.get('exit')}"
            return f"check {e.get('command')!r} {result}"
    if any(e.get("kind") == "rating" and e.get("rating") == "dislike" for e in exp.evidence):
        return "disliked (not a training target)"
    return "no rating and no check (the model's own tool results never count)"


def capture(
    session_id: Annotated[
        str | None, typer.Argument(help="Saved session id (default: the latest).")
    ] = None,
    turn: Annotated[
        int | None, typer.Option("--turn", min=1, help="Question number (default: the last).")
    ] = None,
    like: Annotated[
        bool, typer.Option("--like", help="You checked the answer: it is right.")
    ] = False,
    dislike: Annotated[bool, typer.Option("--dislike", help="The answer is wrong.")] = False,
    correction: Annotated[
        str | None, typer.Option("--correction", help="The right answer, written by you.")
    ] = None,
    checks: Annotated[
        list[str] | None,
        typer.Option(
            "--check",
            help="A command that verifies the turn (e.g. the tests); exit 0 = verified. "
            "Runs in the session's directory. Repeatable.",
        ),
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Record a finished turn and its evidence in the local experience ledger."""
    try:
        if sum((like, dislike, correction is not None)) > 1:
            raise XlrError("Give one of --like, --dislike or --correction.")
        if correction is not None and not correction.strip():
            raise XlrError("--correction needs the right answer.")
        store = SessionStore()
        session = store.load(session_id, lock=False) if session_id else store.latest()
        if session is None:
            raise XlrError("No saved session. Run `xlr sessions ls`.")
        found = turns(session.messages)
        if not found:
            raise XlrError(f"Session {session.id} has no question.")
        if turn is None:
            answered = [t for t in found if t.assistant.strip()]
            picked: Turn = answered[-1] if answered else found[-1]
        elif turn > len(found):
            raise XlrError(f"Session {session.id} has {len(found)} question(s).")
        else:
            picked = found[turn - 1]
        if picked.user == COMPACTED:
            raise XlrError("That question was compacted; its text is no longer in the session.")
        if not picked.assistant.strip():
            raise XlrError(f"Question {picked.index} of {session.id} has no answer.")
        evidence: list[dict[str, Any]] = []
        rating = "like" if like else "dislike" if dislike else "correction" if correction else None
        if rating:
            evidence.append({"kind": "rating", "rating": rating, "at": time.time()})
        cwd = Path(session.cwd) if session.cwd and Path(session.cwd).is_dir() else Path.cwd()
        evidence.extend(_run_check(command, cwd) for command in checks or [])
        exp = Ledger().add(session.id, picked, evidence, preferred_assistant=correction)
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json({**exp.record(), "candidate": exp.label})
        return
    verdict = f"candidate {exp.label}" if exp.label else f"not a candidate: {_why_not(exp)}"
    output.out().print(
        f"{exp.id}  session {exp.session} question {exp.turn} → {verdict}", markup=False
    )


def _excerpt(text: str, width: int = 40) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def experiences(as_json: JsonOpt = False) -> None:
    """List the experience ledger: each turn, whether it is a candidate, whether it was sent."""
    try:
        items = Ledger().experiences()
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json([{**e.record(), "candidate": e.label, "sent": e.sent} for e in items])
        return
    con = output.out()
    if not items:
        con.print("No experiences. Record one with `xlr train capture`.")
    for e in items:
        status = e.label or "-"
        sent = " sent" if e.sent else ""
        con.print(
            f"{e.id}  {e.session} q{e.turn}  {status:<10}{sent:<5}  {_excerpt(e.user)}",
            markup=False,
        )


def send(
    ctx: typer.Context,
    ids: Annotated[list[str], typer.Argument(help="Experience ids to send.")],
    as_json: JsonOpt = False,
) -> None:
    """Send these candidates to the console as preference samples (origin lan).

    Every id must be a candidate not sent before; nothing is sent otherwise.
    The console's in-app training ignores LAN samples unless its settings
    opt in."""
    st = state(ctx)
    ledger = Ledger()
    results: list[dict[str, Any]] = []
    try:
        chosen = [ledger.get(i) for i in dict.fromkeys(ids)]
        for exp in chosen:
            if exp.label is None:
                raise XlrError(f"{exp.id} is not a candidate: {_why_not(exp)}.")
            if exp.sent:
                raise XlrError(f"{exp.id} was already sent.")
        with st.client() as client:
            st.require(client, "prefs", "xlr train send")
            for exp in chosen:
                label, messages, preferred = exp.sample()
                body = client.preference(label, messages, preferred_assistant=preferred)
                path = body.get("path") if isinstance(body.get("path"), str) else None
                ledger.mark_sent(exp, label, path)
                results.append({"id": exp.id, "label": label, "path": path})
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json(results)
        return
    con = output.out()
    for r in results:
        con.print(f"sent {r['id']} as {r['label']} → {r['path'] or '?'}", markup=False)

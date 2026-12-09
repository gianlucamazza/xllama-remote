# SPDX-License-Identifier: MIT
"""Fine-tuning samples for tool calling, sent by the real harness.

Each case of a case folder is in the eval's own format, plus a ``target``:
``{"call": NAME, "args": {...}}`` or ``{"text": "..."}``. A call target may
add an ``answer``: the reply after the tool's result, for an ``answered``
case. Its ``{time}``, ``{weekday}``, ``{day}``, ``{month}`` and ``{year}``
(``_en`` for English names) are read from that result, so the reply teaches
copying the tool's facts, not a fixed text. It runs through
``evals.run`` exactly as ``xlr model eval`` runs a case: the model's profile,
tool retrieval, the system prompt, the environment block and the eval's
fixture folder. A recording client stands in for the console: it keeps the
request the agent sends and answers with the case's target, so nothing is
generated. A sample is that request (messages and tool schemas) followed by
the target turn, one JSON object per line. This is the format xllama's
``xllama-cli --render-train-samples`` renders through the model's own
template and tokenizer (xllama #1173).

    uv run python scripts/train/build_tool_sft.py --model lfm25-1.2b-instruct \\
        --cases scripts/train/cases --out /tmp/it-tools-train.jsonl

The model's profile comes from the console (``GET /v1/models``), read-only:
nothing is generated there, so no console slot is needed. The held-out half
of these cases is the ``it-tools`` eval suite, which never shares a phrasing
with the training cases (tests/test_train_scripts.py).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import hashlib
import json
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self
from unittest import mock

from xllama_remote.api import config as cfgmod
from xllama_remote.api.client import ProgressCallback, XllamaClient
from xllama_remote.api.wire import Completion, Message, ToolCall
from xllama_remote.harness import environment, evals, models
from xllama_remote.harness.evals.cases import SUITE, Case, load_folder

WEEKDAYS_IT = ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica")
MONTHS_IT = (
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
)  # fmt: skip


@dataclass(frozen=True)
class Target:
    """The assistant turn a case teaches: one call, or a text reply."""

    call: str | None = None
    args: dict[str, Any] | None = None
    text: str | None = None
    answer: str | None = None

    @classmethod
    def from_dict(cls, case_id: str, raw: object) -> Target:
        if not isinstance(raw, dict):
            raise ValueError(f"{case_id}: no target")
        call, text = raw.get("call"), raw.get("text")
        if (call is None) == (text is None):
            raise ValueError(f"{case_id}: a target is a call or a text, not both or neither")
        if call is not None:
            args, answer = raw.get("args", {}), raw.get("answer")
            if not isinstance(call, str) or not call or not isinstance(args, dict):
                raise ValueError(f"{case_id}: a call target needs a name and an args object")
            if answer is not None and (not isinstance(answer, str) or not answer.strip()):
                raise ValueError(f"{case_id}: an answer needs text")
            return cls(call=call, args=args, answer=answer)
        if "answer" in raw:
            raise ValueError(f"{case_id}: only a call target has an answer")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{case_id}: a text target needs text")
        return cls(text=text)

    def completion(self) -> Completion:
        if self.call is None:
            return Completion(content=self.text, finish_reason="stop")
        call = ToolCall("call_1", self.call, json.dumps(self.args or {}, ensure_ascii=False))
        return Completion(content=None, tool_calls=[call], finish_reason="tool_calls")


def answer_text(template: str, result: str) -> str:
    """The answer with the facts of a ``get_current_time`` result
    (``2026-12-09T04:45:12+01:00 Europe/Rome (Wednesday)``) filled in."""
    try:
        moment = _dt.datetime.fromisoformat(result.split()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"no time in the tool result {result!r}") from exc
    hour = moment.hour % 12 or 12
    return template.format(
        time=f"{moment:%H:%M}",
        time_en=f"{hour}:{moment:%M} {'AM' if moment.hour < 12 else 'PM'}",
        weekday=WEEKDAYS_IT[moment.weekday()],
        weekday_en=f"{moment:%A}",
        day=moment.day,
        month=MONTHS_IT[moment.month - 1],
        month_en=f"{moment:%B}",
        year=moment.year,
    )


def moment_for(case_id: str) -> _dt.datetime:
    """A fixed local time per case, spread over the year and the day, so the
    answers do not all carry the minute the samples were built in."""
    h = hashlib.sha256(case_id.encode()).digest()
    zone = _dt.datetime.now().astimezone().tzinfo
    return _dt.datetime(2026, 1 + h[0] % 12, 1 + h[1] % 28, h[2] % 24, h[3] % 60, tzinfo=zone)


@contextlib.contextmanager
def frozen_clock(moment: _dt.datetime) -> Iterator[None]:
    """The harness's clock (the environment block and ``get_current_time``)
    reads ``moment`` while a case is built: the two agree, as they do live."""

    class Clock(_dt.datetime):
        @classmethod
        def now(cls, tz: _dt.tzinfo | None = None) -> Self:
            fixed = cls.fromtimestamp(moment.timestamp(), moment.tzinfo)
            return fixed if tz is None else fixed.astimezone(tz)

    with (
        mock.patch.object(_dt, "datetime", Clock),
        mock.patch.object(environment, "datetime", Clock),
    ):
        yield


def load(folder: Path) -> list[tuple[Case, Target]]:
    """The folder's cases (eval format, any v1 category: the training set
    also teaches abstention with no tools, which ``it-tools`` does not
    measure) and their targets. A target must be what the case expects: its
    call is one of ``expect``, its text needs ``None`` among them. An answer
    needs an ``answered`` case, which runs on to the reply."""
    targets: dict[str, Target] = {}
    for path in sorted(folder.glob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            if line.strip():
                raw = json.loads(line)
                targets[raw["id"]] = Target.from_dict(raw["id"], raw.get("target"))
    out: list[tuple[Case, Target]] = []
    for case in load_folder(folder, SUITE):
        target = targets[case.id]
        if target.call not in case.expect:
            raise ValueError(f"{case.id}: target {target.call!r} is not in expect {case.expect}")
        if (target.answer is not None) != case.answered:
            raise ValueError(f"{case.id}: an answer goes with an answered case, and only there")
        out.append((case, target))
    return out


class RecordingClient(XllamaClient):
    """Stands in for the console: keeps each request the agent sends and
    answers the first with the case's target. The turn after a call, in an
    ``answered`` case, gets the target's answer filled from the tool's
    result, so the run ends there."""

    def __init__(self) -> None:
        super().__init__("http://recording.invalid/v1")
        self.target = Target(text="ok")
        self.requests: list[tuple[list[Message], list[dict[str, Any]]]] = []

    def complete(
        self,
        messages: Sequence[Message],
        *,
        on_progress: ProgressCallback | None = None,
        check: Callable[[], None] | None = None,
        **options: Any,
    ) -> Completion:
        self.requests.append((list(messages), list(options.get("tools") or [])))
        if len(self.requests) == 1:
            return self.target.completion()
        if len(self.requests) > 2 or self.target.answer is None:
            raise ValueError("the harness asked again after the target's turn")
        return Completion(content=self.answer(messages), finish_reason="stop")

    def answer(self, messages: Sequence[Message]) -> str:
        assert self.target.answer is not None
        last = messages[-1]
        if last.get("role") != "tool" or not isinstance(last.get("content"), str):
            raise ValueError("the turn after the call does not end with the tool's result")
        return answer_text(self.target.answer, str(last["content"]))


def sample(
    case: Case, target: Target, request: tuple[list[Message], list[dict[str, Any]]]
) -> dict[str, Any]:
    """The request followed by the target turn. A call to a tool the request
    did not offer (retrieval left it out) cannot be learned: the model would
    be taught to call a schema it never saw."""
    messages, schemas = request
    offered = {s["function"]["name"] for s in schemas}
    if target.call is not None and target.call not in offered:
        raise ValueError(
            f"{case.id}: {target.call} is not among the offered tools {sorted(offered)}"
        )
    return {
        "id": case.id,
        "messages": [*messages, target.completion().as_message()],
        "tools": schemas,
    }


def build(
    pairs: list[tuple[Case, Target]], model: str, profile: models.ModelProfile
) -> list[dict[str, Any]]:
    """One sample per case, from the first request the harness sends for it,
    and for an answered case a second one: the request after the tool's
    result, then the answer. Each case runs on its own fixed clock."""
    client = RecordingClient()
    out: list[dict[str, Any]] = []
    for case, target in pairs:
        client.target = target
        client.requests = []
        with frozen_clock(moment_for(case.id)):
            evals.run(client, model, cases=[case], agent_options={"profile": profile}, seed=None)
        if not client.requests:
            raise ValueError(f"{case.id}: the harness sent no request")
        out.append(sample(case, target, client.requests[0]))
        if target.answer is not None:
            if len(client.requests) != 2:
                raise ValueError(f"{case.id}: the harness did not ask for the answer")
            messages, schemas = client.requests[1]
            reply = Completion(content=client.answer(messages), finish_reason="stop")
            out.append(
                {
                    "id": f"{case.id}#answer",
                    "messages": [*messages, reply.as_message()],
                    "tools": schemas,
                }
            )
    return out


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--base-url", help="Console API URL (default: the active xlr profile's).")
    p.add_argument("--model", required=True, help="The model the samples are for.")
    p.add_argument("--cases", type=Path, required=True, help="Folder of cases with targets.")
    p.add_argument("--out", type=Path, required=True, help="JSONL file to write.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    base_url = args.base_url or cfgmod.resolve().base_url
    pairs = load(args.cases)
    with XllamaClient(base_url, negotiate_sampling=True) as client:
        listed = {m.id: m for m in client.list_models()}
        entry = listed[args.model].raw if args.model in listed else None
        profile = models.resolve(args.model, backend="xllama", client=client, entry=entry)
    samples = build(pairs, args.model, profile)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples), encoding="utf-8"
    )
    print(f"{len(samples)} samples for {args.model} -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

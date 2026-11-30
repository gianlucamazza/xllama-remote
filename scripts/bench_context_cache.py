# SPDX-License-Identifier: MIT
"""Prompt-cache reuse of the context ladder once a history overflows.

Usage: uv run python scripts/bench_context_cache.py MODEL [--rounds 14] [--modes minimal,stable]

Replays one synthetic agent run that grows past the model's context window:
a task, then rounds of a read_file call and a ~1200-character result. Each
round sends the fitted history once, as the agent would before its next step,
with a short reply (max_tokens 8): what is measured is the prompt, not the
answer. Per request it records prompt and cached tokens (the backend's usage)
and the wall time, for each fitting mode:

- minimal: today's default, each request fitted on its own with the least cut;
- stable: a FitState kept across the run (cut down to LOW_WATER when needed).

The console keeps one cached prefix, so the modes run one after the other on
the same model; the first request of each mode starts cold. Uses the
configured console (profile / XLR_BASE_URL) and talks only to its LAN API.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from xllama_remote.cli.state import State
from xllama_remote.harness.context import FitState, estimate_tokens, fit, reply_reserve
from xllama_remote.harness.tools import get_tools

RESULT = (
    "def total(items):\n    return sum(item.price * item.quantity for item in items)\n\n" * 12
)[:1200]


def history(rounds: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a coding agent. Use the tools to answer."},
        {"role": "user", "content": "Find where the order total is computed and explain it."},
    ]
    for i in range(rounds):
        call_id = f"call_{i}"
        out.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": f"src/module_{i}.py"}),
                        },
                    }
                ],
            }
        )
        out.append({"role": "tool", "tool_call_id": call_id, "content": f"# module {i}\n{RESULT}"})
    return out


def run(model: str, rounds: int, mode: str) -> list[dict[str, Any]]:
    st = State()
    rows = []
    with st.client() as client:
        prof = st.model_profile(client, model)
        schemas = [t.schema() for t in get_tools("read")]
        state = FitState() if mode == "stable" else None
        full = history(rounds)
        reserve = reply_reserve(8)
        for step in range(1, rounds + 1):
            messages = full[: 2 + 2 * step]
            fitted = fit(messages, n_ctx=prof.n_ctx, reserve=reserve, tools=schemas, state=state)
            start = time.monotonic()
            done = client.complete(fitted, model=model, max_tokens=8, tools=schemas)
            seconds = time.monotonic() - start
            usage = done.usage
            rows.append(
                {
                    "mode": mode,
                    "step": step,
                    "sent": len(fitted),
                    "estimate": estimate_tokens(fitted, schemas),
                    "prompt": usage.get("prompt_tokens"),
                    "cached": usage.get("cached_tokens"),
                    "seconds": round(seconds, 2),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    return rows


# --chat: the owner's session of 2026-11-30 (gemma4-e2b, tools all) and ten
# more short exchanges. Each request is what the REPL sends for that turn;
# the history holds these fixed replies, so every candidate sees the same text.
CHAT: list[tuple[str, list[dict[str, Any]]]] = [
    ("ciao, come va?", [{"role": "assistant", "content": "Ciao! Sto molto bene, grazie."}]),
    (
        "wow, sei stato velocissimo a rispondere",
        [{"role": "assistant", "content": "Sono qui per questo!"}],
    ),
    (
        "che ore sono?",
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "get_current_time", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "t1",
                "content": "2026-11-30T16:13:04+01:00 Europe/Rome (Monday)",
            },
            {"role": "assistant", "content": "L'ora attuale è 16:13."},
        ],
    ),
    ("che giorno è?", [{"role": "assistant", "content": "Oggi è il 30 novembre 2026."}]),
    (
        "chi ti ha creato?",
        [{"role": "assistant", "content": "Sono un modello addestrato da Google."}],
    ),
    *(
        (question, [{"role": "assistant", "content": f"Risposta breve {i}."}])
        for i, question in enumerate(
            [
                "come stai oggi?",
                "raccontami una barzelletta",
                "grazie mille",
                "che tempo fa di solito a Roma?",
                "quanto fa 12 per 7?",
                "traduci buongiorno in inglese",
                "dimmi un proverbio",
                "cosa sai fare?",
                "ok perfetto",
                "a domani",
            ]
        )
    ),
]
CHAT_MODES = {
    "base": {},
    "env-first": {"drop_old_env": True},
    "compact": {"compact_env": True},
    "all-tools": {"all_tools": True},
    "combined": {"drop_old_env": True, "compact_env": True, "all_tools": True},
}


def chat_run(model: str, mode: str) -> list[dict[str, Any]]:
    """One pass over CHAT as the REPL would send it, with the ``mode`` candidate."""
    from xllama_remote.harness.agent import Agent
    from xllama_remote.harness.permissions import Permissions
    from xllama_remote.harness.turn import offered_tools

    flags = CHAT_MODES[mode]
    st = State()
    rows = []
    with st.client() as client:
        prof = st.model_profile(client, model)
        pool = get_tools("all")
        state = FitState()
        history: list[dict[str, Any]] = []
        for step, (question, reply) in enumerate(CHAT, start=1):
            tools = offered_tools(
                pool,
                question,
                max_tools=prof.max_tools,
                history=history,
                all_when_small=bool(flags.get("all_tools")),
            )
            agent = Agent(
                client,
                tools=tools,
                permissions=Permissions(cwd=Path(".").resolve()),
                model=model,
                profile=prof,
                fit_state=state,
                drop_old_env=bool(flags.get("drop_old_env")),
                compact_env=bool(flags.get("compact_env")),
            )
            base, block = agent._opening(history, "it")
            messages = [*base, *block, {"role": "user", "content": question}]
            offered = [*agent.tools, *agent._controls(agent.tools)]
            fitted = agent._fitted(messages, offered, agent.n_ctx)
            schemas = [t.schema() for t in offered]
            start = time.monotonic()
            done = client.complete(fitted, model=model, max_tokens=8, tools=schemas or None)
            seconds = time.monotonic() - start
            usage = done.usage
            rows.append(
                {
                    "mode": mode,
                    "step": step,
                    "tools": [t.name for t in offered],
                    "prompt": usage.get("prompt_tokens"),
                    "cached": usage.get("cached_tokens"),
                    "seconds": round(seconds, 2),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
            history += [*block, {"role": "user", "content": question}, *reply]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--rounds", type=int, default=14)
    parser.add_argument("--modes", default="minimal,stable")
    parser.add_argument(
        "--chat",
        action="store_true",
        help=f"replay a short multi-turn chat; --modes from {', '.join(CHAT_MODES)}",
    )
    args = parser.parse_args()
    summary = {}
    for mode in args.modes.split(","):
        rows = chat_run(args.model, mode) if args.chat else run(args.model, args.rounds, mode)
        warm = rows[1:]  # the first request of a mode starts cold
        prompt = sum(r["prompt"] or 0 for r in warm)
        cached = sum(r["cached"] or 0 for r in warm)
        summary[mode] = {
            "requests": len(warm),
            "cached_share": round(cached / prompt, 3) if prompt else None,
            "uncached_tokens": prompt - cached,
            "median_s": statistics.median(r["seconds"] for r in warm),
            "total_s": round(sum(r["seconds"] for r in warm), 1),
        }
    print(json.dumps({"model": args.model, "rounds": args.rounds, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
"""Memory of the daemon's turn event log (``daemon/turnlog.TurnLog``) on long turns.

Usage: uv run python scripts/bench_turnlog.py [--tokens 1000,10000,100000,1000000]

A daemon turn keeps every event it sent until the next turn replaces it, so a
client that connects late (or reconnects with ``Last-Event-ID``) can replay
it. The bulk of a long turn is ``text`` and ``reasoning`` deltas, one event per
streamed chunk: ``service._run`` adds ``{"type": "text", "text": chunk}`` per
``StreamEvent``, and the console streams about one token per chunk. This
fills a ``TurnLog`` the same way, one event per token with token-sized
strings (2-8 characters, as a tokenizer splits prose), and reports for each
size:

- ``events``: ``len(TurnLog.events)``;
- ``MiB``: memory held after the turn (tracemalloc, current) and at peak;
- ``B/event``: held bytes per event;
- ``replay``: a late subscriber's full replay, ``since(0)`` plus one
  ``json.dumps`` per event as the SSE writer does (time and the bytes sent).

How long the console takes to stream that many tokens is the other half of
the question: at a decode rate of R tokens/s a turn of N tokens streams for
N/R seconds. ``--tok-s`` adds that column for a rate you measured (no
default: ``xlr model show`` prints the console's figure where it has one).
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc

from xllama_remote.daemon.turnlog import TurnLog

# Token-sized pieces of prose, as a BPE tokenizer streams them.
PIECES = (" the", " model", " reads", " a", " file", ",", " then", " writes", "\n", " def")


def measure(tokens: int) -> dict[str, float]:
    tracemalloc.start()
    start = time.perf_counter()
    log = TurnLog("e" * 8, 1)
    for i in range(tokens):
        log.add({"type": "text", "text": PIECES[i % len(PIECES)]})
    fill = time.perf_counter() - start
    held, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    start = time.perf_counter()
    events, _done = log.since(0)
    sent = sum(len(json.dumps(event, ensure_ascii=False)) for event in events)
    replay = time.perf_counter() - start
    return {
        "events": len(log.events),
        "held_mib": held / 2**20,
        "peak_mib": peak / 2**20,
        "bytes_per_event": held / max(tokens, 1),
        "fill_s": fill,
        "replay_s": replay,
        "replay_mib": sent / 2**20,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens", default="1000,10000,100000,1000000")
    parser.add_argument("--tok-s", type=float, default=None, help="decode rate, for the duration")
    args = parser.parse_args()
    print("tokens    events   held MiB  peak MiB  B/event  fill s  replay s  replay MiB  stream")
    for tokens in (int(n) for n in args.tokens.split(",")):
        r = measure(tokens)
        stream = f"{tokens / args.tok_s / 60:.0f} min" if args.tok_s else "-"
        print(
            f"{tokens:>8} {r['events']:>8.0f} {r['held_mib']:>9.1f} {r['peak_mib']:>9.1f}"
            f" {r['bytes_per_event']:>8.0f} {r['fill_s']:>7.2f} {r['replay_s']:>9.2f}"
            f" {r['replay_mib']:>11.1f}  {stream}"
        )


if __name__ == "__main__":
    main()

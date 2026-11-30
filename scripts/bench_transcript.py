# SPDX-License-Identifier: MIT
"""Time the fullscreen transcript's layout work on long conversations.

Usage: uv run python scripts/bench_transcript.py [--entries 2000] [--tokens 20000]

Measures what a paint costs (``Transcript.create_content``):
- streaming: a long answer arrives in small deltas; each frame lays out the
  provisional preview again (the whole preview is re-wrapped per change);
- settled: a conversation of N exchanges (Markdown answers, tool lines),
  first layout, an ordinary repaint, and a resize (everything re-laid out);
- find: one Ctrl+F step over all rows.
A frame budget of 16 ms (60 Hz) is the bar; the chat repaints at most 8 times
a second while busy, so 125 ms is where it would visibly lag."""

from __future__ import annotations

import argparse
import statistics
import time

from xllama_remote.ui.transcript import Transcript

ANSWER = (
    "Here is **an answer** with a list:\n\n- first point\n- second point\n\n"
    "```python\ndef f(x):\n    return x * 2\n```\n\nAnd a closing paragraph that is long enough "
    "to wrap over a couple of lines at eighty columns, like most real answers do.\n"
)


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:.1f} ms"


def streaming(tokens: int, width: int, height: int) -> None:
    page = Transcript()
    page.write_user("write something long")
    page.create_content(width, height)
    text, times = "", []
    word = "token "
    for i in range(tokens):
        text += word if i % 40 else word + "\n"
        if i % 25 == 0:  # ~ one paint per 25 tokens (8 fps at 200 tok/s)
            page.preview(text)
            start = time.perf_counter()
            page.create_content(width, height)
            times.append(time.perf_counter() - start)
    tail = times[-len(times) // 10 :]
    print(
        f"streaming {tokens} tokens: frames {len(times)}, median {_ms(statistics.median(times))},"
        f" last 10% median {_ms(statistics.median(tail))}, max {_ms(max(times))}"
    )


def settled(entries: int, width: int, height: int) -> None:
    page = Transcript()
    for i in range(entries):
        page.write_user(f"question {i}")
        page.write(f"● read_file path=notes/{i}.txt\n", role="tool")
        page.write("  ⎿ line one\n     line two\n", role="tool")
        page.write_answer(ANSWER)
    start = time.perf_counter()
    rows = page.row_count(width)
    first = time.perf_counter() - start
    page.create_content(width, height)
    start = time.perf_counter()
    page.create_content(width, height)
    repaint = time.perf_counter() - start
    start = time.perf_counter()
    page.create_content(width - 1, height)
    resize = time.perf_counter() - start
    start = time.perf_counter()
    page.find("question 1", 0)
    find = time.perf_counter() - start
    print(
        f"settled {entries} exchanges ({rows} rows): first layout {_ms(first)},"
        f" repaint {_ms(repaint)}, resize {_ms(resize)}, find step {_ms(find)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--entries", type=int, default=2000)
    parser.add_argument("--tokens", type=int, default=20000)
    parser.add_argument("--width", type=int, default=100)
    parser.add_argument("--height", type=int, default=40)
    args = parser.parse_args()
    streaming(args.tokens, args.width, args.height)
    settled(args.entries, args.width, args.height)


if __name__ == "__main__":
    main()

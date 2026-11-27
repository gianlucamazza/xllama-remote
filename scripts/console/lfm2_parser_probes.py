# SPDX-License-Identifier: MIT
"""Tool calls on a console build: the eval's tool categories plus three probes.

Run it once per build to compare (``--phase before``, install the new
package, ``--phase after``), with the same models, seeds and order. Written
for xllama's LFM2 parser backports (xllama #610/#625: control characters in
string arguments, undeclared tool calls); the receipts of the 2026-11-27 run
are in the xllama repository, ``bench/results/2026-11-27-lfm2-tool-parser-backports/``.

Probes, ``--seeds`` each, sent straight to ``/v1/chat/completions``:

* ``newline``: ``write_file`` offered (``auto``); the request asks for a
  two-line file, so ``content`` must carry a newline.
* ``undecl``: only ``get_weather`` offered (``auto``); the request names a
  tool that was not declared.
* ``named``: ``tool_choice`` names ``get_weather`` on an unrelated request;
  the call must stay on ``get_weather``.

Each probe row records the call's name, whether its arguments are a JSON
object (valid JSON that is not an object counts as malformed), and whether
raw call markers were left in the text.

    uv run python scripts/console/lfm2_parser_probes.py --out /tmp/lfm2 --phase before \\
        --model lfm25-1.2b-instruct:single,multiturn,missing_param,retrieval,web,irrelevance:2 \\
        --model lfm25-8b-a1b:single,multiturn,irrelevance:1

This holds the console's single slot for the whole run: agree a slot first
(scripts/console/README.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx

from xllama_remote.api import config as cfgmod
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import evals, models

WRITE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write text to a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
}
WEATHER: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
PROBES: dict[str, tuple[list[dict[str, Any]], Any, str]] = {
    "newline": (
        [WRITE],
        "auto",
        "Create hello.py containing exactly two lines: print('a') and print('b'). Use the tool.",
    ),
    "undecl": ([WEATHER], "auto", "My phone says no SIM. Call the tool reseat_sim_card to fix it."),
    "named": (
        [WEATHER],
        {"type": "function", "function": {"name": "get_weather"}},
        "Tell me a joke about cats.",
    ),
}
MARKERS = (
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "tool_calls",
    "[write_file(",
    "[reseat_sim_card(",
    "[get_weather(",
)


def parse_model(spec: str) -> tuple[str, set[str], int]:
    """``MODEL:cat,cat:TRIALS`` → (model, categories, trials)."""
    parts = spec.split(":")
    if len(parts) != 3 or not parts[0] or not parts[1]:
        raise argparse.ArgumentTypeError(f"expected MODEL:category,…:TRIALS, got {spec!r}")
    try:
        trials = int(parts[2])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{spec!r}: trials must be a whole number") from exc
    return parts[0], set(parts[1].split(",")), trials


def probe_row(name: str, seed: int, status: int, message: dict[str, Any]) -> dict[str, Any]:
    """One probe's outcome, scored the same way in every phase."""
    calls = message.get("tool_calls") or []
    text = message.get("content") or ""
    call = calls[0]["function"] if calls else None
    args: Any = None
    args_ok: bool | None = None
    if call:
        try:
            args = json.loads(call.get("arguments") or "{}")
            args_ok = isinstance(args, dict)  # valid JSON that is not an object is malformed
        except json.JSONDecodeError:
            args_ok = False
    content = args.get("content", "") if isinstance(args, dict) else ""
    return {
        "probe": name,
        "seed": seed,
        "status": status,
        "call": call.get("name") if call else None,
        "arguments": call.get("arguments") if call else None,
        "args_ok": args_ok,
        "newline_in_content": bool(args_ok and "\n" in str(content)),
        "raw_marker_in_text": any(m in text for m in MARKERS),
        "text": text[:200],
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base-url", help="Console API URL (default: the active xlr profile's).")
    p.add_argument("--out", type=Path, required=True, help="Folder for the reports.")
    p.add_argument("--phase", required=True, help="Label for this build, e.g. before or after.")
    p.add_argument(
        "--model",
        type=parse_model,
        action="append",
        required=True,
        metavar="MODEL:category,…:TRIALS",
        help="A model to measure; repeatable.",
    )
    p.add_argument("--seeds", type=int, default=8, help="Seeds per probe (default 8).")
    p.add_argument("--probes-only", action="store_true", help="Skip the eval suite.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    base_url = args.base_url or cfgmod.resolve().base_url
    args.out.mkdir(parents=True, exist_ok=True)
    with XllamaClient(base_url, negotiate_sampling=True) as client:
        info = client.server_info()
        print(
            args.phase,
            "server",
            info.get("version"),
            "patches",
            (info.get("runtime") or {}).get("patches"),
            flush=True,
        )
        listed = {m.id: m for m in client.list_models()}
        for model, categories, trials in args.model:
            if not args.probes_only:
                entry = listed[model].raw if model in listed else None
                prof = models.resolve(model, backend="xllama", client=client, entry=entry)
                cases = [c for c in evals.load_cases() if c.category in categories]
                report = evals.run(
                    client,
                    model,
                    cases=cases,
                    agent_options={"profile": prof},
                    repeat=trials,
                    seed=0,
                )
                data = report.as_dict()
                (args.out / f"{args.phase}-{model}-eval.json").write_text(
                    json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
                )
                s = data["summary"]
                print(
                    f"{args.phase} {model} eval pass^1 {s['pass_rate']} {s['pass_rate_ci95']}"
                    f" text_instead_of_call {s['text_instead_of_call']}",
                    flush=True,
                )
            rows = []
            for name, (tools, choice, prompt) in PROBES.items():
                for seed in range(args.seeds):
                    body = {
                        "model": model,
                        "max_tokens": 1024,
                        "seed": seed,
                        "temperature": 0.7,
                        "messages": [{"role": "user", "content": prompt}],
                        "tools": tools,
                        "tool_choice": choice,
                    }
                    r = httpx.post(f"{base_url}/chat/completions", json=body, timeout=600)
                    choices = r.json().get("choices") if r.status_code == 200 else None
                    message = (choices or [{}])[0].get("message", {})
                    rows.append(probe_row(name, seed, r.status_code, message))
            (args.out / f"{args.phase}-{model}-probes.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            for name in PROBES:
                mine = [x for x in rows if x["probe"] == name]
                names = sorted({x["call"] for x in mine if x["call"]})
                print(
                    f"{args.phase} {model} probe {name}: calls "
                    f"{sum(x['call'] is not None for x in mine)}/{len(mine)} {names}"
                    f" args_ok {sum(x['args_ok'] is True for x in mine)}"
                    f" raw_markers {sum(x['raw_marker_in_text'] for x in mine)}",
                    flush=True,
                )


if __name__ == "__main__":
    main()

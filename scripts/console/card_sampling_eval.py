# SPDX-License-Identifier: MIT
"""Paired eval: a model's current sampling vs its model card's values.

Each model runs the eval suite twice, one block per arm (never interleaved,
so a hybrid model's prefix checkpoints cannot favour one arm):

* ``base``: the profile xlr resolves today (overrides, catalogue). Fields
  the request leaves out take the server's defaults.
* ``card``: the same profile with the card's values in it.

Then ``evals.compare`` pairs the two by case. Reports go to ``--out`` as
``<model>-<arm>.json``; the 2026-11-27 run's receipts are in the xllama
repository, ``bench/results/2026-11-27-lfm25-card-sampling/``.

    uv run python scripts/console/card_sampling_eval.py --out /tmp/card \\
        --card "lfm25-1.2b-instruct:temperature=0.1,top_k=50,repetition_penalty=1.05" \\
        --card "lfm25-8b-a1b:temperature=0.2,top_k=80,repetition_penalty=1.05" \\
        --only single,irrelevance,multiturn,abstention,chat --trials 2

This holds the console's single slot for the whole run: agree a slot first
(scripts/console/README.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from xllama_remote.api import config as cfgmod
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import evals, models

CARD_FIELDS = {"temperature": float, "top_p": float, "top_k": int, "repetition_penalty": float}


def parse_card(spec: str) -> tuple[str, dict[str, Any]]:
    """``MODEL:field=value,…`` → (model, {field: value})."""
    model, sep, rest = spec.partition(":")
    if not sep or not model or not rest:
        raise argparse.ArgumentTypeError(f"expected MODEL:field=value,…, got {spec!r}")
    values: dict[str, Any] = {}
    for item in rest.split(","):
        name, eq, raw = item.partition("=")
        if not eq or name not in CARD_FIELDS:
            known = ", ".join(CARD_FIELDS)
            raise argparse.ArgumentTypeError(f"{item!r}: expected one of {known} = a number")
        try:
            values[name] = CARD_FIELDS[name](raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{item!r}: {exc}") from exc
    return model, values


def arms(base: models.ModelProfile, card: dict[str, Any]) -> dict[str, models.ModelProfile]:
    """The two arms: the profile as resolved, and the same with the card's
    values as explicit overrides, so they are sent on every backend (a
    console that applies its own model values sends only overrides)."""
    return {"base": base, "card": base.with_overrides(**card)}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base-url", help="Console API URL (default: the active xlr profile's).")
    p.add_argument("--out", type=Path, required=True, help="Folder for the reports.")
    p.add_argument(
        "--card",
        type=parse_card,
        action="append",
        required=True,
        metavar="MODEL:field=value,…",
        help="A model and its card's values; repeatable.",
    )
    p.add_argument("--only", help="Comma-separated eval categories (default: the whole suite).")
    p.add_argument("--trials", type=int, default=3, help="Trials per case (default 3).")
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    base_url = args.base_url or cfgmod.resolve().base_url
    only = set(args.only.split(",")) if args.only else None
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [c for c in evals.load_cases() if only is None or c.category in only]
    with XllamaClient(base_url, negotiate_sampling=True) as client:
        print("sampling fields the server takes:", sorted(client.sampling_fields()), flush=True)
        listed = {m.id: m for m in client.list_models()}
        for model, card in args.card:
            entry = listed[model].raw if model in listed else None
            base = models.resolve(model, backend="xllama", client=client, entry=entry)
            for arm, prof in arms(base, card).items():
                print(
                    f"== {model} {arm} {prof.sampling} {len(cases)} cases × {args.trials}",
                    flush=True,
                )
                report = evals.run(
                    client,
                    model,
                    cases=cases,
                    agent_options={"profile": prof},
                    repeat=args.trials,
                    seed=0,
                )
                data = report.as_dict()
                (args.out / f"{model}-{arm}.json").write_text(
                    json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
                )
                s = data["summary"]
                print(
                    f"   pass^1 {s['pass_rate']} {s['pass_rate_ci95']} empty {s['empty_replies']}"
                    f" abstention {s['abstention']} median_s {s['median_seconds']}",
                    flush=True,
                )
            paired = evals.compare(
                json.loads((args.out / f"{model}-card.json").read_text(encoding="utf-8")),
                json.loads((args.out / f"{model}-base.json").read_text(encoding="utf-8")),
            )
            print("   card vs base:", json.dumps(paired), flush=True)


if __name__ == "__main__":
    main()

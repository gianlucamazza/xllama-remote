# Console measurements (hardware in the loop)

Scripts that measure a model or a server change on a real console, through
the LAN API, the way `xlr model eval` does. They decided what went into
xllama: the LFM2.5 model-card sampling and the LFM2 tool-call parser
backports. Their receipts live in the xllama repository, under `bench/results/`.

| Script                  | Measures                                                                                                                          | Receipts (xllama)                                        |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| `card_sampling_eval.py` | A model's current sampling vs its card's values, paired by case (`evals.compare`), one block per arm                              | `bench/results/2026-11-27-lfm25-card-sampling/`          |
| `lfm2_parser_probes.py` | Tool calls on a build: the eval's tool categories, plus probes for multi-line arguments, undeclared tools and a named tool choice | `bench/results/2026-11-27-lfm2-tool-parser-backports/`   |

Both take `--base-url` (the default is the active xlr profile's) and write
JSON reports to `--out`; `--help` lists the rest.

## Rules for the console

The console has one compute slot and is shared.

- Agree a slot before a long run. A run holds the slot for its whole length,
  and a request from someone else in the middle disturbs both: a 503, and a
  prefix cache that is no longer the one each arm built.
- One request at a time. The scripts never send in parallel.
- Never reinstall the revision already installed: an in-place reinstall of the
  same version can leave the LAN port timing out (xllama #603). Install only a
  higher revision. An in-place downgrade is not possible.
- To compare two builds, run the same script, models, seeds and order on each,
  and keep each phase's output separate (`--phase before`/`after`).
- Before publishing receipts in xllama, redact them: the console's address
  reads `console`, temporary paths read `/tmp/eval-<dir>`, and there is no client
  name or version. The harness is not part of the receipts.

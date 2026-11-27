# Task fixtures

Small projects the `task` suite copies into a fresh folder for each run
(`cases/task/*.jsonl` names one in `fixture`). Each has a README saying how
its tests run (`python3 -m unittest`, standard library only). Their bugs are
deliberate and documented here, never in the fixture itself, because the
model reads the folder.

- `receipt`: prices, discounts and VAT. `parse_percent("15%")` returns 15
  instead of 0.15, so the discount and VAT tests fail.
- `greeter`: `python3 app.py` crashes with a `KeyError`: the code reads
  `user["first"]`, the data has `first_name`.
- `shapes`: area helpers used by a report and its tests; no bug, for
  changes that span files.

Ruff, mypy and pytest skip this folder (`pyproject.toml`): it is data.
The model runs `python3` from the bubblewrap sandbox, so fixtures use the
standard library only.

# Contributing

Inference stays on the backend: changes belong to the client, the agent harness or the docs.

Maintainer: Gianluca Mazza, Independent AI consultant.

## Setup

Python 3.11 or newer. [uv](https://docs.astral.sh/uv/) is the project manager.

```bash
uv sync --group dev --all-extras   # mypy needs the mcp and web extras; their tests skip without them
uv run pre-commit install
uv run xlr --help
```

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy                # src and tests/fakes (pyproject)
uv run pytest -n auto      # in parallel; plain `uv run pytest` works too
uv build && scripts/smoke_installed.sh dist   # the wheel as installed: clean venvs, the real xlr
```

CI runs them on Ubuntu with `uv sync --frozen --group dev --all-extras`: ruff and mypy on Python 3.12, pytest on 3.11, 3.12 and 3.13 (in parallel, with coverage, which fails under 93%; the `xlr` processes the e2e and daemon tests start are measured too, through coverage's subprocess patch in `pyproject.toml`) and on Windows and macOS with 3.12 (without bubblewrap there: `sandbox.probe()` says it is Linux-only and the sandbox tests skip on that probe), plus `node --check` on the web client, `uv build` and `scripts/smoke_installed.sh dist`, which the release workflow also runs before it publishes. Each test has a 120 s timeout. Shared fakes and helpers go in `tests/support/` (or `tests/fakes/`, type-checked); a test module never imports another. Wait on a condition (`tests/support/wait.until`) or move a clock (`tests/support/clock.Clock`), not a fixed `sleep`. Every test starts with the colour and terminal variables (`FORCE_COLOR`, `NO_COLOR`, `TERM`…) cleared and an 80×24 size (`neutral_terminal_env` in `tests/conftest.py`): a test that needs one sets it with `monkeypatch`. No `type: ignore` or `noqa`: fix the type or the code.

The tests that need bubblewrap (the `run_shell` sandbox, the eval's confined `verify`) or node (the web client under a fake DOM) are skipped on a machine without them. CI installs both and sets `XLR_REQUIRE_SANDBOX=1` and `XLR_REQUIRE_NODE=1`, which turn those skips into failures; set them yourself to check that your machine really runs them. Mark a new test of this kind with `needs(...)` from `tests/conftest.py`. A test that needs something one OS lacks is marked with the check the code itself makes: permission bits with `api.atomic.POSIX_MODES`, a pseudo-terminal with `os.openpty`. Tests that start real `xlr` processes use `tests/support/processes.py` (folders of their own on every OS, a stop the OS can deliver).

## Testing without a console

`tests/fakes/xllama.py` is a fake xllama LAN API with no model: `/health`, `/v1/models`, and chat completions as JSON or SSE in the v1.10 shapes (role delta, `content` and `reasoning_content` deltas, a final chunk with `finish_reason` and usage including `cached_tokens` and `reasoning_tokens`, `[DONE]`, keepalives, a tool proposal in one delta). It is as strict as the console where xlr could otherwise get away with something: one compute slot (a second request at the same time gets `503 busy`), `Connection: close` on every response, an exact `Content-Length` required, 404s for an unknown model or path, and `cached_tokens` only when the new request repeats the previous prompt and reply. Keepalives come after `keepalive_s` of silence (the console's is 5 s). Markers in the last user message pick the path: `[read PATH]`, `[write PATH]`, `[shell CMD]`, `[think]`, `[length]`, `[slow]`, `[error]`; anything else answers `ok: <message>`, and a tool result answers `done: …`.

- `tests/e2e/` runs real `xlr` processes and a real `xlr daemon start` against it over sockets, with an environment of their own (no proxies, no real config or cache, the busy retry on): in-process runs, `xlr run` and the REPL through the daemon, approvals over the API, one console request at a time, cancel, reasoning and `length` replies, the web page, a clean stop.
- To try xlr by hand: `uv run python -m tests.fakes.xllama --port 18999` (`--keepalive 5`, the console's, and `--prefill S` for a silent prefill), then `XLR_BASE_URL=http://127.0.0.1:18999/v1 xlr --no-daemon …`. Without `--no-daemon`, a daemon of yours that is running would answer instead, with your real console; separate `XDG_CONFIG_HOME`/`XDG_DATA_HOME` keep your config and sessions out of it.
- `tests/live/` is the other way round: the same contract against a real console (`XLR_LIVE_BASE_URL`), which needs the console to yourself.

## Rules

- The console script is `xlr`. Do not name a binary, module, or extra `xllama-cli`.
- Do not add inference code, model files, or a default console address.
- Do not put IP addresses, hostnames, serial numbers, internal paths, or credentials in the tree. Docs use `<console-ip>`. Tests use RFC 2606 `.invalid` hosts for a console, and loopback for servers they start themselves (the fake xllama, a daemon).
- Do not invent benchmark numbers or performance claims.
- Do not reference forks of xllama. The API contract is [gianlucamazza/xllama `docs/api-endpoint.md`](https://github.com/gianlucamazza/xllama/blob/main/docs/api-endpoint.md).
- Keep later features on the roadmap until they have mocked-HTTP tests.

## Pull requests

Use the PR template. Say how you verified (pytest, ruff, mypy). Update `CHANGELOG.md` `[Unreleased]` and the docs in the same PR as the code. Do not merge to `main` from an agent branch without review.

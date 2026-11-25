# Contributing

This is a private repository. Changes should stay a thin client for the xllama LAN API.

Maintainer: Gianluca Mazza, Independent AI consultant.

## Setup

Python 3.11 or newer. [uv](https://docs.astral.sh/uv/) is the project manager.

```bash
uv sync
uv run pre-commit install
uv run xlr --help
```

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

CI runs the same on Ubuntu for Python 3.11, 3.12, and 3.13.

## Rules

- The console script is `xlr`. Do not name a binary, module, or extra `xllama-cli`.
- Do not add inference code, model files, or a default console address.
- Do not put IP addresses, hostnames, serial numbers, internal paths, or credentials in the tree. Docs use `<console-ip>`. Tests use RFC 2606 `.invalid` hosts.
- Do not invent benchmark numbers or performance claims.
- Do not reference forks of xllama. The API contract is [gianlucamazza/xllama `docs/api-endpoint.md`](https://github.com/gianlucamazza/xllama/blob/main/docs/api-endpoint.md).
- Keep later features on the roadmap until they have mocked-HTTP tests.

## Pull requests

Use the PR template. Say how you verified (pytest, ruff, mypy). Do not merge to `main` from an agent branch without review.

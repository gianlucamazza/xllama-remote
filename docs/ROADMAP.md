# Roadmap

Private early client. Scope is sliced so each step stays a thin HTTP front-end.

## MVP (this repository)

- Installable `xlr` console script (not `xllama-cli`)
- Config: show and set the LAN API base URL (flag > `XLR_BASE_URL` > config file)
- `xlr models` — `GET /v1/models`, highlight `"active": true`
- `xlr chat` — `POST /v1/chat/completions`, non-stream and `--stream` SSE
- Error mapping for unreachable, 503 busy, 404 missing model
- Tests with mocked HTTP; GitHub Actions on Ubuntu for Python 3.11–3.13

## Next slices

Documented only. Not implemented in the MVP.

1. **`xlr pull`** — `POST /api/pull` (NDJSON progress). Trusted catalogue ids only; no arbitrary URLs.
2. **`xlr embeddings`** — `POST /v1/embeddings` (OpenAI shape; `float` or `base64`).
3. **`xlr image`** — `POST /v1/images/generations` (prompt, steps 1–4, seed). Shares the busy slot with chat.
4. **`xlr preferences`** — `POST /v1/preferences` (same contract as the on-console rate op).
5. **`xlr training status`** — `GET /v1/training/status` (read-only snapshot; does not start a job).
6. **Interactive REPL** — multi-turn chat on a trusted network, still one HTTP request per turn, still no local inference.

## Explicitly later or never

- Tool-proposal UX (`tools` / `tool_choice`) — the wire format is documented in Architecture so a later slice can key off Content-Type; MVP chat is plain prompts.
- Health probe sugar (`GET /` / `GET /health`) as a dedicated command
- Shipping `xlr` as a public PyPI package while the repo is private

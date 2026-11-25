# Architecture

`xllama-remote` is a Python package with a console script `xlr`. Inference stays on the console; this process is an HTTP client **and** a client-side agent harness. xllama proposes tool calls but never executes them (xllama ADR 0004/0005); `xlr` executes them on the PC, only after its permission engine allows them.

## Layers

```mermaid
flowchart TB
  CLI["cli/ (typer): one-shot commands, repl, doctor"] --> Agent["agent: tool loop + guards"]
  CLI --> Sessions["sessions: JSONL store"]
  Agent --> Tools["tools/: registry + builtins"]
  Agent --> Perm["permissions: deny > path > protected > ask/allow"]
  Agent --> Hooks["hooks: pre_tool / post_tool"]
  Agent --> Context["context: token budget + compaction"]
  CLI --> Context
  Agent --> Client["client: typed HTTP, busy retry, stream integrity"]
  CLI --> Client
  Client --> LAN["xllama LAN API (console, foreground, opt-in)"]
```

Code is split by layer under `src/xllama_remote/`; lower layers never import upper ones (`api` ← `harness` ← `ui` ← `cli`).

| Package / module | Role |
| --- | --- |
| `api/config` | Resolve base URL and profile; `[agent]` and `[[hooks]]` tables |
| `api/catalog` | `n_ctx`, display name and tool capability per model id (the API exposes only ids) |
| `api/errors` | Typed errors, each with a stable exit code |
| `api/sse` | `data:` frames with `[DONE]` tracking; NDJSON for `/api/pull` |
| `api/client` | Every LAN API endpoint; 503 retry; truncation detection; tool-call parsing |
| `harness/context` | Token estimate (chars/3) and the compaction ladder |
| `harness/sessions` | Append-only JSONL conversations under the platform data dir |
| `harness/permissions` | Decides each tool call; enforced in code, never in the prompt |
| `harness/tools/` | `read_file`, `list_dir`, `grep`, `write_file`, `edit_file`, `run_shell`; profiles |
| `harness/hooks` | User shell commands around tool calls; exit 2 blocks |
| `harness/agent` | Model turn → validate → permit → hooks → run → `tool` message → repeat |
| `ui/repl` | Multi-turn chat with slash commands and an agent mode |
| `ui/doctor` | Config → TCP → `/health` → `/v1/models` → one-token chat |
| `ui/output` | stdout for data, stderr for diagnostics, `--json`, `NO_COLOR` |
| `cli/` | Thin typer layer: argument parsing and wiring only |

Tests mirror the layers: `tests/api`, `tests/harness`, `tests/cli`, plus `tests/live` against a console.

## Wire contract (xllama `docs/api-endpoint.md`)

- Base `http://<host>:<port>/v1`, default port 11434, plain HTTP, no auth. `/health` and `/api/*` live at the origin (no `/v1`).
- Bodies are bytes with `Content-Length`; the server answers `411` to `Transfer-Encoding`.
- Single slot: a second request gets `503 {"error":{"message":"busy"}}`. The client retries with jittered backoff (0.25 s doubling to 4 s, budget `--wait`, default 30 s) **only before a reply starts**; a started stream is never replayed.
- Streams: `chat.completion.chunk` events, a final chunk with `finish_reason` and `usage`, then `data: [DONE]`. No `[DONE]` → `StreamTruncatedError` (exit 5) with the partial text kept. A mid-stream `{"error":…}` event raises.
- The parser is chosen by Content-Type: 1.7.0.0 answers a streamed tool proposal with one JSON completion; 1.8.0.0 with SSE after parsing, including indexed `delta.tool_calls[]`.
- Errors: OpenAI routes `{"error":{"message","type","code"?,"param"?}}`, Ollama routes `{"error":"…"}`. `404 is not on this console` → missing model; any other 404 → wrong base URL or older server. `context_length_exceeded` → `ContextLengthError(param)`.
- No version endpoint exists, so capabilities are detected by behaviour.

## Agent loop

1. Fit history to the model context (`catalog.n_ctx`, default 2048) minus the server's reply reserve `max(max_tokens, 250) + 1`.
2. `POST /v1/chat/completions` with the profile's tool schemas, `tool_choice: auto`, temperature 0.1.
3. No tool calls → final answer. Otherwise, for each call: parse JSON args, validate against the schema, check permissions (with a preview of writes), run `pre_tool` hooks, run the tool, truncate the output (1500 chars, head + tail), run `post_tool` hooks, append a `tool` message with the matching `tool_call_id`.
4. Guards: `--max-steps` (8); the same call 3× → `doom_loop`; more than 2 rounds of malformed calls → `error`; `context_length_exceeded` with `param=tools` drops a tool, otherwise the history budget shrinks by 30%.

Small-model choices behind this: at most six short, conventionally named tools per request; whole-file writes or exact unique replacements instead of diffs; one step at a time with state held by the harness, not the model.

## Context ladder

1. Truncate tool outputs over 1500 chars.
2. Replace all but the newest 3 tool results with a stub.
3. Drop the oldest turn groups. An assistant message with `tool_calls` drops together with its tool results. The system message and the current turn are never dropped.

The server trims too; trimming here first keeps transcripts valid (no orphaned `tool` messages) and visible.

## Permission model

Order: `deny` patterns (any mode) → path must resolve inside `--cwd` (symlinks resolved) → protected paths (`.git`, `.ssh`, `.aws`, `.gnupg`, `.env`, `.netrc`) never written; secret stores never read → reads allowed → writes ask (or `--accept-edits`) → shell asks unless it matches `allow_shell` without shell metacharacters (or `--yolo`). Without an interactive terminal, anything that would ask is denied.

## Exit codes

`0` ok · `1` API/runtime error or agent stopped early · `2` usage/config · `3` console unreachable · `4` busy after retries · `5` truncated stream.

## Out of scope

Inference, model conversion, MSIX packaging, the on-console UI, Ollama `/api/chat` (xllama does not implement it), exposing the console port publicly, and a baked-in console address.

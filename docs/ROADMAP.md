# Roadmap

## v0.2 (this branch)

- Every LAN API endpoint as a command: `health`, `models`, `chat`, `pull`, `embed`, `image`, `prefs`, `train status`
- Config profiles; `--json` on read commands; stable exit codes; `xlr doctor`
- 503 retry before a reply starts; truncated-stream detection; route-vs-model 404s
- Resumable JSONL sessions (`-c`, `--cid`, `--save`, `xlr sessions`)
- Client-side context budget and compaction for 2048-token models
- Agent harness: `xlr agent`, tool profiles, permission engine, hooks, guards
- `xlr repl` with slash commands and agent mode
- Live contract suite (`tests/live`, gated by `XLR_LIVE_BASE_URL`)

## Next

1. **Measure tool-calling success per model** on the console with the live suite, and tune the system prompt and tool descriptions from the results.
2. **Summarising compaction**: `/compact` that asks the model for a "state so far" message, for long REPL sessions.
3. **Keyword tool selection**: pick ≤3 tools per turn from the task text instead of a fixed profile.
4. **OS sandbox for `run_shell`** on Linux (bubblewrap, network off).
5. **MCP client**: MCP tools registered in the same registry, off by default, enabled per server. Their schemas are verbose, so this needs keyword tool selection first to fit in 2048 tokens.
6. **LAN discovery**: opt-in `xlr discover` probing `/health` on the local /24.

## Asks for the xllama server

- A `version` (and capability list) on `/health`, so the client can stop detecting 1.7 vs 1.8 by behaviour.
- `n_ctx`, `kind` and display name on `/v1/models`, so `catalog.py` does not have to mirror `manifest.json`.

## Not planned

- Running inference on the PC
- Public package or binary distribution while the repo is private (`uv tool install` covers it)
- A full-screen TUI

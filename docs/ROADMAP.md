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

## Done since v0.2

- **Tool use measured per model**: `xlr model eval` (114 cases, BFCL-style categories, `--save`/`--compare`/`--variant`). The system prompt, tool descriptions, environment placement and reply language were tuned from it. lfm25-8b-a1b on the console (1.8.1.1819) passed all 79 cases the suite had then.
- **Tool selection per turn**: instead of a keyword router (removed), BM25 retrieval (`harness/tool_retrieval.py`) keeps `list_dir`/`read_file` and picks the rest of `max_tools` from name, description and parameters. It only runs when a profile is larger than `max_tools`. On the local LFM2.5-1.2B (llama.cpp, 2026-11-25), retrieval recall is 62/68 on the suite and 17/23 on the `retrieval` cases (12 MCP-style tools). The misses are wording or language mismatches ("meetings" for `list_events`, "scarica" for `fetch`). With `--variant extra-tools`, every case carries those 12 tools; the score was 71/102 without them and 76/102 with them, inside run-to-run noise, so no measurable distraction.
- **Web tools** (`web_search` via SearXNG/Brave, `web_fetch` public-only with URL provenance, BM25 passages). On the local LFM2.5-1.2B (llama.cpp, SearXNG on localhost, 2026-11-26): the 12 `web` cases score 8–9/12 over two runs. The 1.2B answers fresh-fact questions from memory (Sanremo, Node.js version) and calls `get_current_time` for "minutes in a day". A web line in the system prompt and a "current information" tool description both scored 7/12, so neither was kept. The whole suite: a first run gave 85/114 without web tools and 81/114 with them on every case (`--variant web`, web tools last), so they were kept to `-t web`. A second run, with the web tools in the default profile's order (before `get_current_time`), gave 79/114 and 83/114: the difference is within run-to-run noise. A `[web]` table now puts them in the `read`, `edit` and `shell` profiles too, and `in_profiles = false` opts out. Without `[web]` the default stays offline.

## Next

- **Web tools on the console models**: run the `web` cases and `--variant web` (now the default profile when `[web]` is set) on lfm25-8b-a1b and the other console models, and tune from there. Browsers and JavaScript pages stay with MCP (Playwright).

- **Semantic tool retrieval**, only if MCP use shows BM25 misses that matter: embeddings from a backend with a separate embedding endpoint. Not on xllama, where embeddings share the single resident session with chat.

## Asks for the xllama server

- A `version` (and capability list) on `/health`, so the client can stop detecting 1.7 vs 1.8 by behaviour.
- `n_ctx`, `kind` and display name on `/v1/models`, so `catalog.py` does not have to mirror `manifest.json`.

## Not planned

- Running inference on the PC
- Public package or binary distribution while the repo is private (`uv tool install` covers it)
- A full-screen TUI

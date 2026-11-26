# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- OS sandbox for `run_shell` on Linux (`[agent] sandbox = "auto"|"bwrap"|"off"`, `sandbox_read = [...]`): bubblewrap. Only system directories are visible (read-only). `/tmp`, `/var/tmp`, `/run` and home are empty, so no host sockets are reachable. Writes go only to `--cwd`, where `.git` is read-only and secret stores are masked (symlink targets included). No network, cleared environment. A cwd containing home, or with more than 50 000 entries to check, is refused; so is a `sandbox_read` path that is home, contains it or is a secret store, and secret stores inside read paths are masked. `xlr doctor` reports the sandbox.
- `/compact` asks the model for a summary of older turns (tool results included) and puts it at the start of the latest user message (roles keep alternating; a transcript too long for `n_ctx` is cut from the oldest side, inside a long line if needed; refuses only when nothing fits); `/compact trim` keeps the old mechanical trim. The REPL notes once when the history stops fitting `n_ctx`.
- MCP client (`[mcp]` extra, official SDK): `[mcp.servers.<name>]` with `command` (stdio) or `url` (Streamable HTTP, `bearer_token_env` over https only), `enabled`, `allow`, `tools`, `env`, `timeout_s`. Tools join every profile but `none` and are trimmed per turn by retrieval. New risk `mcp` asks unless allowed, `deny` matches `server.tool`. `xlr mcp ls` (also names `tools`/`allow` entries the server lacks).
- `xlr discover [--subnet CIDR] [--port] [--save]`: finds xllama consoles on the local network (TCP connect, then `/health` must say `service: xllama`), RFC 1918 and link-local IPv4 ranges of ≤1024 addresses only; by default this machine's network (netmask on Linux), or the /24 around it when the network is larger or its size unknown, with a note, no proxy; `--save` stores the single console found as `base_url`.
- Web tools (`-t web`, also in `all`): `web_search` through SearXNG or the Brave Search API (`[web] search`), `web_fetch` for public pages only (pinned DNS, redirects re-checked against the address and the permission rules, robots.txt for model-found URLs, 2 MB, text/HTML via the `[web]` extra's trafilatura) returning the BM25-best passages within 1500 characters. New risk `web`: searches ask unless `allow_search`; a fetch runs without asking only for a URL the user typed or a web tool returned, on an `allow_domains` host. `xlr doctor` checks the provider. 12 `web` eval cases and `--variant web`.
- Tool retrieval eval: 23 `retrieval` cases (it/en/es/fr/de) whose tool is one of 12 MCP-style `extra_tools`, a `retrieval_recall` metric (expected tool among those offered, apart from the model's call) and `--variant extra-tools` (the 12 tools on every case).
- `language = "system"` (OS locale, opt-in); `config show` prints backend and reply language.
- xllama `/health` capabilities and `/v1/models` metadata (xllama #572) are used when the server reports them.
- 12 short-turn irrelevance cases ("ciao", "ok", "grazie"…). On lfm25-8b-a1b (console): 77/79 → 79/79 with the fix below.

### Changed

- With a `[web]` section, `web_search` (when a provider is set) and `web_fetch` join the `read`, `edit` and `shell` profiles, so they are on by default; `[web] in_profiles = false` keeps them to `-t web` and `all`. A bare `[web]` header counts; without `[web]` nothing changes. `--variant web` now offers the web tools in that same order.
- BM25 tool retrieval indexes parameter names and descriptions too (as Anthropic's tool search does); ties keep profile order.

### Fixed

- `xlr model eval --variant` help described it as a label; it selects a harness variant.
- Trust prompt in the home directory offers only once/no (it used to accept "always" and silently not save it).
- Reasoning models got too few tokens on the plain chat path (empty replies); one `reply_budget` rule now covers agent, chat and evals.
- `xlr model eval --compare` counted content-check failures as passes.
- Reasoning models could still spend the whole 512-token reply on thinking and answer nothing (lfm25-8b-a1b on the console: 656 prompt tokens, 512 generated inside `<think>`, n_ctx 2048). Their reply budget is now what the fitted prompt leaves in `n_ctx`, on the agent, chat and REPL paths (live: 751 and 767 tokens, answered). An empty reply cut at `max_tokens` now says so instead of printing nothing, an empty answer is stored as `""` instead of `null`, and the agent path passes `reasoning_content` on, so `/thinking on` shows it there too.


### Added

- Workspace trust (`xlr trust`, `run --trust`, REPL prompt always/once/no); home is never trusted as a whole.
- `get_current_time` tool in every profile (MCP `time` server pattern). Eval, local lfm25-1.2b: date/time/cwd questions with tools 6/18 → 15/18.
- Eval suite v1 + `environment` category (10 cases, content checks, agent and chat modes).

### Changed

- `list_dir` behaves like `ls`: dotfiles only with `all=true`; secret stores are never listed.


### Added

- Any OpenAI-compatible backend (`backend = "openai"`, `api_key_env`), xllama auto-detected; xllama-only commands gated.
- Layered `ModelProfile` with per-field sources (override, backend probe, models.dev, xllama catalogue, defaults); `XLR_MODEL`; no default model in code.
- Eval suite v1 (57 cases) with `xlr model eval --save/--compare/--variant/--only`.
- Explicit reply language (`language`, `XLR_LANG`, `--lang`, `/lang`) with model-card coverage warnings.
- `<environment_context>` block per request; reasoning from `reasoning_content`/`reasoning`/`thinking`.

### Removed

- Keyword tool router, stopword language detection, the "claimed action" regex retry, the translated-weekday date line (replaced by the standard mechanisms above).


### Changed (breaking)

- `xlr` alone opens the REPL; `xlr run` replaces `chat` and `agent` (`-t none` is plain chat, `-o text|json|stream-json`).
- Grouped commands: `model ls|show|pull|eval`, `config show|set|use|profile …`, `train status|prefs`, `sessions … resume`.
- Code split into `api/`, `harness/`, `ui/`, `cli/`.

### Added

- `xlr model eval`: 11 fixed tool-use cases through the real pipeline. On a Series S: lfm25-350m 11/11, lfm25-1.2b-instruct 9/11, lfm25-8b-a1b 11/11, llama32-3b 11/11.
- Per-request tool selection, explicit reply language, `<think>` handling for reasoning models, retry when a reply claims an action without a tool call.

### Fixed

- Tool descriptions say paths are relative, with an example (read_file success on lfm25-1.2b: 0/8 → 4/8 alone).
- Catalogue 404s on `model pull` no longer blame the base URL; ids are matched case-insensitively.


### Security

- `grep` checks every file it visits: no secrets, no symlinks out of cwd.
- Protected names match case-insensitively and by prefix (`.env.local`, `.envrc`, `.GIT`).
- xlr's own config and data directories are never written by tools (no self-granted `allow_shell` or hooks).
- `deny` rules also match the resolved cwd-relative path (`./x`, absolute paths).
- `allow_shell` never auto-allows arguments with `/`, `~`, `..` or `$`.

### Fixed

- Resumed agent sessions no longer duplicate a message or lose the system prompt.
- A doom-loop stop answers every pending tool call; the loop counts consecutive repeats only.
- The agent never runs a tool it stopped offering; an overflow that cannot shrink is raised at once.
- REPL/`chat -c` after agent turns send plain history (no tool messages) on the plain path.
- Stdin is read only for `-` or an empty prompt, so idle stdin never hangs.
- `pull` fails if the stream ends before `success`; missing tool-call ids are numbered like the server.


### Added

- Commands for every LAN API endpoint: `health`, `pull`, `embed`, `image`, `prefs`, `train status`.
- `xlr doctor`, config profiles, `--json` output, stdin prompts, stable exit codes.
- Resumable sessions (`-c`, `--cid`, `--save`, `xlr sessions`) and a client-side context budget.
- Agent harness (`xlr agent`, `xlr repl` agent mode): tool profiles, permission engine, hooks, loop guards.
- Live contract tests (`tests/live`, gated by `XLR_LIVE_BASE_URL`). MIT licence.

### Fixed

- A 404 from a wrong base URL no longer claims the model is missing.
- A stream that ends without `[DONE]` is reported (exit 5) instead of looking complete.
- `finish_reason: length` is reported.
- `xlr config --set` keeps the other keys in the config file.
- The HTTP client no longer follows redirects, so a prompt is never re-sent to another host.

### Changed

- `503 busy` is retried for up to `--wait` seconds before a reply starts.
- Exit codes: config errors 2, unreachable 3, busy 4 (were all 1).

## [0.1.0] scaffold

### Added

- Private scaffold for `xlr`, a thin remote CLI for the xllama LAN API.
- Config resolution: `--base-url`, then `XLR_BASE_URL`, then a platformdirs config file.
- `xlr models` (`GET /v1/models`) with `[active]` on the loaded model.
- `xlr chat` (`POST /v1/chat/completions`), including `--stream` SSE until `data: [DONE]`.
- Error mapping for unreachable API, HTTP 503 busy, and HTTP 404 missing model.

### Changed

- `xlr --help` states that the LAN API is plain HTTP with no authentication and is for a trusted LAN or a private tunnel.
- HTTP client does not follow redirects.
- An SSE stream that closes without `data: [DONE]` is an error.

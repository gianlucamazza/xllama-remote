# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

# xllama-remote (`xlr`)

Remote command-line client and agent harness for [xllama](https://github.com/gianlucamazza/xllama): local LLM inference on Xbox Series X|S. `xlr` talks to the console's OpenAI-compatible LAN API from a laptop, phone, or script. It does not run models itself. When the model proposes tool calls, `xlr` can run them on your PC, only with your permission. Independent project, not affiliated with or endorsed by Microsoft.

This repository is **private** and **early**. The CLI is named `xlr` on purpose. Do not confuse it with `xllama-cli`, which is the host-inference binary in the xllama repo.

Maintained by Gianluca Mazza, Independent AI consultant.

**License: MIT** ([`LICENSE`](LICENSE))

## Mission

Use xllama on the console from other devices on a trusted network, without copying inference code into this client. `xlr` is a thin HTTP front-end: it follows the xllama LAN API contract, stays safe by default (no baked-in console address, no authentication because the API has none), and leaves generation on the Xbox.

## Status

Private, early (v0.2). Every LAN API endpoint has a command, plus sessions, a REPL and an agent harness. CI runs against a mocked API; `tests/live` runs against a real console. Next steps are in [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Install

Requires Python 3.11 or newer. The repo is private, so GitHub access is required.

With [uv](https://docs.astral.sh/uv/):

```bash
uv tool install git+https://github.com/gianlucamazza/xllama-remote.git
```

With [pipx](https://pipx.pypa.io/):

```bash
pipx install git+https://github.com/gianlucamazza/xllama-remote.git
```

From a clone, for development:

```bash
uv sync
uv run xlr --help
```

## Quickstart

On the console: open xllama, keep it in the **foreground**, and enable **Settings → LAN API** (opt-in, default off). The panel shows the base URL `http://<console-ip>:<port>/v1`. The default port is **11434**.

```bash
xlr config profile add xbox http://<console-ip>:11434 --default
xlr doctor                       # config → TCP → /health → models → 1-token chat
xlr                              # interactive REPL (tools: read)
xlr run "quali file ci sono qui?"
git diff | xlr run -t none "Write a commit message for this diff:" -
xlr model ls
xlr model eval                   # how well the active model uses tools
```

## Config

Resolution order: `--base-url` → `XLR_BASE_URL` → profile (`--profile`/`-p` → `XLR_PROFILE` → `default_profile`) → top-level `base_url` in `config.toml` (platformdirs; on Linux `~/.config/xlr/config.toml`). There is **no** default console address.

```bash
xlr config                                   # resolved URL, source, profiles
xlr config --set http://<console-ip>:11434   # /v1 is appended
xlr config --set http://<console-ip>:11434 --name tv --model lfm25-1.2b-instruct --default
xlr -p tv models
```

Optional harness settings in the same file:

```toml
[agent]
allow_shell = ["git status", "git diff*", "git log*"]  # no ; | & > $ .. ~ or /abs args
deny = ["*rm -rf*", "write_file:*.lock"]            # always refused

[[hooks]]
event = "pre_tool"          # or "post_tool"; JSON payload on stdin
matcher = "run_shell"       # tool-name glob, default "*"
command = "~/bin/xlr-audit" # exit 2 blocks the call
```

## Commands

| Command | What it does |
| --- | --- |
| `xlr` | REPL. `/help`, `/model`, `/tools`, `/thinking on`, `/compact`, `/clear`, `/exit` |
| `xlr run TASK…` | One task. `-t none` plain chat · `read` (default) · `edit` · `shell` · `all` · `auto`; `-o text\|json\|stream-json`; `-c`, `--cid`, `--save`; `-` inserts stdin |
| `xlr sessions ls\|show\|rm\|resume` | Saved conversations (JSONL in the platform data dir) |
| `xlr model ls\|show\|pull\|eval` | Console models; `show` = catalogue facts; `eval` = 11-case tool-use check |
| `xlr embed` · `xlr image` | `/v1/embeddings` · SD-Turbo `/v1/images/generations` |
| `xlr train status\|prefs` | On-device training snapshot · preference samples |
| `xlr config show\|set\|use\|profile add\|rm\|ls` | Console address and named profiles |
| `xlr doctor` · `xlr health` | Step-by-step reachability check · liveness |

Global: `--profile/-p`, `--base-url`, `--wait SECONDS` (`XLR_WAIT`, default 30) while the console is busy, `--no-retry`. Exit codes: `2` usage, `3` unreachable, `4` busy, `5` stream cut off.

## Agent harness

The model runs on the console; tools run here. Each request offers a small tool profile (`read` by default: `read_file`, `list_dir`, `grep`). Reads inside `--cwd` run freely. Each turn offers only the tools the request needs (none for small talk, so the reply streams), and the reply language is stated explicitly to the model. Writes and shell commands ask on a terminal and are **refused** when there is no terminal. Paths outside `--cwd`, `.git`, `.ssh`, `.env` and similar are refused in every mode. The default agent model is `lfm25-1.2b-instruct`; `xlr models --json` shows which models are validated for tool calls. Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#agent-loop).

## Security

The xllama LAN API is **plain HTTP with no authentication**, to be used only on a **trusted LAN** or through a **private tunnel**. Keep the app in the foreground; the listener is not a background service.

Off-LAN access belongs on a **private tunnel** (Tailscale, SSH port-forward, or similar). **Never** expose the console port to the internet.

See [`SECURITY.md`](SECURITY.md).

## Docs

- [`docs/MISSION.md`](docs/MISSION.md) — why this client exists
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — components, data flow, compatibility
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — what is done and what is next
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — development setup

The LAN API contract lives in [xllama `docs/api-endpoint.md`](https://github.com/gianlucamazza/xllama/blob/main/docs/api-endpoint.md).

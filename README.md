# xllama-remote (`xlr`)

Model-agnostic command-line client and agent harness for [xllama](https://github.com/gianlucamazza/xllama): local LLM inference on Xbox Series X|S. `xlr` talks to the console's OpenAI-compatible LAN API from a laptop, phone, or script. It does not run models itself. When the model proposes tool calls, `xlr` can run them on your PC, only with your permission. Independent project, not affiliated with or endorsed by Microsoft.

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
# with the MCP client (official SDK):
uv tool install 'xllama-remote[mcp] @ git+https://github.com/gianlucamazza/xllama-remote.git'
# with web_fetch's HTML extractor (trafilatura); extras combine: [mcp,web]
uv tool install 'xllama-remote[web] @ git+https://github.com/gianlucamazza/xllama-remote.git'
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
# or let xlr find it on this network: xlr discover --save
xlr doctor                       # config → TCP → /health → models → 1-token chat
xlr                              # interactive REPL (tools: read)
xlr run "quali file ci sono qui?"
git diff | xlr run -t none "Write a commit message for this diff:" -
xlr model ls
xlr model eval                   # how well the active model uses tools
```

## Config

Resolution order: `--base-url` → `XLR_BASE_URL` → profile (`--profile`/`-p` → `XLR_PROFILE` → `default_profile`) → top-level `base_url` in `config.toml` (platformdirs; on Linux `~/.config/xlr/config.toml`). There is **no** default console address and **no** default model in the code.

```toml
default_profile = "xbox"
language = "it"                      # always reply in Italian; unset = the model mirrors you;
                                     # "system" = OS locale (LC_ALL > LC_MESSAGES > LANG). XLR_LANG, --lang, /lang

[profiles.xbox]                      # xllama on the console (backend auto-detected via /health)
base_url = "http://<console-ip>:11434/v1"
model = "lfm25-8b-a1b"

[profiles.local]                     # any OpenAI-compatible server: Ollama, llama.cpp, LM Studio, vLLM…
base_url = "http://localhost:11434/v1"
backend = "openai"

[profiles.cloud]
base_url = "https://openrouter.ai/api/v1"
backend = "openai"
api_key_env = "OPENROUTER_API_KEY"   # the key itself never goes in this file (or XLR_API_KEY)
model = "meta-llama/llama-3.1-8b-instruct"

[models."meta-llama/llama-3.1-8b-instruct"]   # optional per-model overrides
n_ctx = 16384
max_tools = 6

[agent]
allow_shell = ["git status", "git diff*", "git log*"]  # no ; | & > $ .. ~ or /abs args
sandbox = "auto"                     # run_shell in bubblewrap when it works (Linux); "bwrap" requires it, "off"
sandbox_read = ["~/.local/share/uv"] # extra read-only toolchain paths (not home, not a secret store)
deny = ["*rm -rf*", "write_file:*.lock"]

[[hooks]]
event = "pre_tool"                   # or "post_tool"; JSON payload on stdin; exit 2 blocks
matcher = "run_shell"
command = "~/bin/xlr-audit"
```

What xlr knows about a model (context size, tool support, reasoning, languages, temperature) is resolved per field: your `[models."<id>"]` override → what the backend reports (llama.cpp `/props`, vLLM, Ollama `/api/show`, LM Studio, OpenRouter) → [models.dev](https://models.dev) (cached 24 h; `XLR_OFFLINE=1` or `[models] database = false` to skip) → the xllama catalogue (xllama only) → defaults. `xlr model show ID` prints each value with its source.

xllama-only commands (`model pull`, `image`, `train`) say so on other backends.

### MCP servers

Tools from [MCP](https://modelcontextprotocol.io) servers join the built-in ones (install with `[mcp]`). They are off by default and each server runs only with `enabled = true`:

```toml
[mcp.servers.time]
command = ["uvx", "mcp-server-time"]        # stdio, started and stopped by xlr
enabled = true
allow = ["get_current_time"]                # these run without asking; the rest ask

[mcp.servers.github]
url = "https://api.githubcopilot.com/mcp/"  # Streamable HTTP
bearer_token_env = "GITHUB_TOKEN"           # the token stays in the environment; https only
tools = ["search_issues"]                   # register only these
env = []                                    # stdio only: variables passed to the server
enabled = true
```

`xlr mcp ls` connects and lists what each server offers, and names any entry in `tools` or `allow` the server does not have (also a warning at start). MCP tools are added to any profile except `none`, and per-turn retrieval keeps the request within the model's `max_tools`. Permission rules name them `server.tool`, so `deny = ["github.create_*"]` works. A tool whose name clashes with another one is exposed as `server_tool`. Server stderr goes to `<cache>/xlr/mcp/<name>.log`.

### Web tools

Once your config has a `[web]` table (even an empty one), `web_search` and `web_fetch` join the `read` (default), `edit` and `shell` profiles; `web_search` only with a `search` provider. `in_profiles = false` keeps them on request: `-t web` (or `/tools web`) and `all` always have them. They run on this machine:

```toml
[web]
search = "searxng"                         # or "brave"; omit it for web_fetch only
searxng_url = "http://192.168.1.10:8888"   # your instance, with json in search.formats
# brave_api_key_env = "BRAVE_API_KEY"      # Brave Search API; the key stays in the environment
allow_search = false                       # true: searches run without asking
allow_domains = ["docs.python.org", "*.wikipedia.org"]  # fetched without asking
# in_profiles = false                     # web tools only with -t web / all
```

- `web_search` asks before each query (it leaves your machine) unless `allow_search`.
- `web_fetch` runs without asking only for a URL that is in the conversation (you typed it, or `web_search`/`web_fetch` returned it) on an `allow_domains` host; anything else asks and says when the URL is new. It reaches public internet addresses only (never this machine, the console or your LAN), follows redirects itself (a redirect to another host outside `allow_domains` asks), reads text and HTML up to `max_bytes` (2 MB), and honours robots.txt for URLs the model found.
- A page comes back as the passages that best match the call's `query` (BM25), within the 1500-character tool result, not as a model summary.
- On LFM2.5-1.2B two more tools made no measurable difference: two runs each gave 79–85/114 without them and 81–83/114 with them (`--variant web`, same order as the default profile), within run-to-run noise. `in_profiles = false` is there if you want the default offline.
- Pages that need JavaScript or a login: use an MCP browser server (for example Playwright's) through `[mcp.servers]`.

## Commands

| Command | What it does |
| --- | --- |
| `xlr` | REPL. `/help`, `/model`, `/tools`, `/thinking on`, `/compact` (the model summarizes older turns; `/compact trim` just drops them), `/clear`, `/exit` |
| `xlr run TASK…` | One task. `-t none` plain chat · `read` (default) · `edit` · `shell` · `web` · `all` · `auto`; `-o text\|json\|stream-json`; `-c`, `--cid`, `--save`; `-` inserts stdin |
| `xlr sessions ls\|show\|rm\|resume` | Saved conversations (JSONL in the platform data dir) |
| `xlr model ls\|show\|pull\|eval` | Console models; `show` = catalogue facts; `eval` = tool-use suite (114 cases, `--variant web` adds the web tools) |
| `xlr embed` · `xlr image` | `/v1/embeddings` · SD-Turbo `/v1/images/generations` |
| `xlr train status\|prefs` | On-device training snapshot · preference samples |
| `xlr config show\|set\|use\|profile add\|rm\|ls` | Console address and named profiles |
| `xlr doctor` · `xlr health` | Step-by-step reachability check · liveness |
| `xlr discover [--subnet CIDR] [--save]` | Find consoles on this network (`/health` on port 11434; private ranges ≤1024 addresses, by default this network or the /24 around you if it is larger; opt-in) |
| `xlr trust [PATH]` | Allow tools in a folder (and its subfolders) without asking |
| `xlr mcp ls` | Configured MCP servers and their tools |

Global: `--profile/-p`, `--base-url`, `--wait SECONDS` (`XLR_WAIT`, default 30) while the console is busy, `--no-retry`. Exit codes: `2` usage, `3` unreachable, `4` busy, `5` stream cut off.

## Agent harness

The model runs on the backend; tools run here. Tools act only in folders you trust: the first run in a folder asks (always / once / no), `xlr trust [PATH]` trusts it ahead of time, `run --trust` for one run; your home directory is never trusted as a whole. Each request offers the chosen tool profile (`read` by default: `list_dir`, `read_file`, `grep`, `get_current_time`, plus `web_search`/`web_fetch` once `[web]` is configured) with `tool_choice: auto`; larger sets (e.g. MCP) are trimmed per request with BM25 retrieval to the model's `max_tools`. Every request carries a fresh `<environment_context>` (cwd, git, ISO date with timezone, OS), never stored in the session. Reasoning comes from the API's `reasoning_content` when the server provides it (`/thinking on` shows it); a reasoning model's reply may use whatever the prompt leaves in `n_ctx`, because its thinking counts against the same budget as the answer. Reads inside `--cwd` run freely; writes and shell commands ask on a terminal and are **refused** without one; on Linux an allowed command runs in a bubblewrap sandbox (system directories read-only, no home, no host sockets, no network, writes only in `--cwd`; `xlr doctor` shows it); `.git`, `.ssh`, `.env*` and xlr's own config are refused in every mode.

Measure a model before relying on it: `xlr model eval [ID] --save`, then `--compare <report>` after a change. `--variant extra-tools` adds 12 MCP-style tools to every case; `retrieval_recall` says how often BM25 kept the tool the case needs. Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#agent-loop).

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

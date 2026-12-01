# xllama-remote (`xlr`)

Command-line client and agent harness for [xllama](https://github.com/gianlucamazza/xllama) (local LLM inference on Xbox Series X|S) and any OpenAI-compatible server. Use the console from a laptop, phone or script on a trusted network: generation stays on the backend, and when the model proposes tool calls, `xlr` runs them on your PC only with your permission. It follows the xllama LAN API contract and stays safe by default: no baked-in console address, and no fake authentication (the API has none). Why it exists: [`docs/MISSION.md`](docs/MISSION.md).

**Status:** private, early (v0.11.0, 2026-12-01). Every OpenAI-compatible LAN API endpoint and xllama's pull, preference and training routes have a command (the Ollama-native routes are not used), plus sessions, a REPL and an agent harness; CI runs against a mocked API and, end to end, against a fake xllama (`tests/fakes`, `tests/e2e`); `tests/live` against a real console. The CLI is named `xlr` on purpose: `xllama-cli` is the host-inference binary in the xllama repo.

Independent project, not affiliated with or endorsed by Microsoft. Maintained by Gianluca Mazza, Independent AI consultant. **License: MIT** ([`LICENSE`](LICENSE)).

## Install

Requires Python 3.11 or newer. The repo is private, so GitHub access is required.

With [uv](https://docs.astral.sh/uv/):

```bash
uv tool install git+https://github.com/gianlucamazza/xllama-remote.git
# with the MCP client (official SDK):
uv tool install 'xllama-remote[mcp] @ git+https://github.com/gianlucamazza/xllama-remote.git'
# with web_fetch's HTML extractor (trafilatura); extras combine: [mcp,web]
# [daemon] adds the local runtime daemon (Starlette, Uvicorn)
uv tool install 'xllama-remote[web] @ git+https://github.com/gianlucamazza/xllama-remote.git'
```

Extras: `mcp` (MCP client), `web` (page extraction for `web_fetch`), `eval` (lingua, for the eval's `language_match`).

With [pipx](https://pipx.pypa.io/):

```bash
pipx install git+https://github.com/gianlucamazza/xllama-remote.git
```

From a clone, for development:

```bash
uv sync --group dev --all-extras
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

## Commands

| Command | What it does |
| --- | --- |
| `xlr` | REPL (sessions are saved unless `--no-save`). `/help [COMMAND]` lists the commands by group: Conversation (`/history`, `/compact [trim]`, `/clear`), Model & tools (`/model [ID]`, `/tools`, `/thinking`, `/lang`), Session (`/status`, `/help`, `/exit`); aliases `/models`, `/m`, `/q`, `/quit`; a mistyped command gets a suggestion |
| `xlr run TASK…` | One task; `-` inserts stdin. Saved only with `--save`; `-c` / `--cid ID` continue a session |
| `xlr sessions ls\|show\|rm\|resume` | Saved conversations (JSONL in the platform data dir) |
| `xlr model ls\|show\|use\|pull\|eval` | Backend models (embedding and image models are marked, and never picked for chat; `ls` shows id, status (`loaded`, `default`, a non-chat role) and the backend's name in columns); `show` = every resolved field with its source; `use [ID]` = show or set the default model for new sessions, checked like `/model` (`--unset` clears it); `eval` = tool-use suite (160 cases; `--suite task`: multi-step tasks scored on the outcome) |
| `xlr embed` · `xlr image` | `/v1/embeddings` · SD-Turbo `/v1/images/generations` |
| `xlr train status\|prefs` | On-device training snapshot · preference samples (`prefs LABEL --user … --assistant … [--preferred …]`) |
| `xlr config show\|set\|use\|profile add\|rm\|ls` | Console address and named profiles |
| `xlr doctor` · `xlr health` | Step-by-step reachability check (server version and capabilities when reported) · liveness |
| `xlr discover [--subnet CIDR] [--port] [--timeout S] [--save]` | Find consoles on this network (`/health` on port 11434, TCP connect timeout 0.5 s; private ranges ≤1024 addresses, by default this network or the /24 around you if it is larger; opt-in) |
| `xlr trust [PATH]` | Allow tools in a folder (and its subfolders) without asking |
| `xlr mcp ls` | Configured MCP servers and their tools |
| `xlr daemon start\|status\|token [--rotate]` | Local runtime daemon (install with `[daemon]`): HTTP on 127.0.0.1 (`[daemon] port`, default 8434; `--host <LAN address> --allow-lan` for a phone on a trusted LAN), every request needs the bearer token kept in a `0600` file. It runs sessions and turns over HTTP+SSE, asks tool approvals of the attached client, and serves one console request at a time ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#local-daemon)). Open `http://127.0.0.1:8434/` (or the LAN address with `--allow-lan`) for the web client: paste the token once, pick or start a session, chat, switch the model or tool profile, delete a session, and allow or deny tool calls from a phone |
| `xlr attach [ID]` | The REPL on a session of the running daemon (default: the latest). With a daemon running, `xlr`, `xlr sessions resume` and `xlr run` with tools attach to it by themselves; `--no-daemon` keeps them in this process |

### Interactive REPL

- **Enter** sends the prompt, **Alt+Enter** inserts a newline, and **Tab** completes slash commands and their arguments. Multiline paste stays in the editor until you send it.
- **Ctrl+R** searches this run's input history. **Ctrl+C** clears a draft or interrupts a reply. **Ctrl+D** exits from an empty prompt.
- The interactive REPL shows progress while sending a request, waiting for output or retrying a busy or rate-limited backend.
- Fullscreen chat displays text as it streams and formats the completed reply as Markdown. With `--no-alt-screen`, the line editor shows a short preview and renders the final Markdown in the terminal scrollback. If a stream is interrupted, the partial reply stays visible and the incomplete turn is left out of the saved conversation.

Use `xlr --plain-repl` or `xlr sessions resume --plain-repl` for the basic prompt. The REPL also uses it automatically with redirected streams or `TERM=dumb`. Set `NO_COLOR=1` for monochrome editing and plain replies. Use `xlr -c --no-save` to read the last session without updating its file.

Use `xlr sessions resume --pick` to search and select a saved session in the terminal. Inside the chat, `/sessions` opens the same picker (this chat marked `[this chat]`; a list with `--plain-repl`): Enter reopens the chosen session in place of this one, which stays saved, and Del twice deletes a session (never the open one; through the daemon when one runs). `/sessions ID` (or the start of an ID) opens that session directly, and `/new` starts a new session with the same tools and folder. The reopened session brings its own model, tools and folder; edit approvals start again. Resuming a session shows its ID, title and active model. Use `/history` to show the last five exchanges, or `/history N` for up to 50. A compacted prompt appears as `[compacted question]` with its saved answer. `/model ID` switches to a chat model the backend serves: the id is matched ignoring case (and `name` matches Ollama's `name:latest`); on xllama an unlisted id is refused, with suggestions or, for a model of the console's catalogue not downloaded yet, `xlr model pull ID`; other backends may serve ids they don't list (OpenRouter `:online` variants, proxies), so there an unlisted id is tried with a warning; context, tool count, reply budget, reasoning and temperature follow the new model, the session records it at once, and on xllama a note says the console loads it now. Bare `/model` opens a picker (or lists the models with `--plain-repl`). The picker lists this chat's model first, then the saved default, the model the backend has loaded, the other downloaded models A–Z and, on xllama, the chat models of the console's own catalogue (`GET /api/catalog`, xllama ≥ 1.11) not downloaded yet; an older console gets no download suggestions, and a note says why. Each row has the id, its status (`chat`, `default`, `loaded`, `not downloaded` or `cannot download now`, joined by ` · `), what the backend says the model can do (`tools`, `reasoning`) and the backend's name for the model (format and size on xllama; `not in the catalogue` for a downloaded model xllama has no entry for), last, so a narrow terminal cuts the name and never the status; `--plain-repl` and `xlr model ls` list models the same way. The details pane gives context size, tool calling, reasoning, languages and sampling (each value with its source: model card, server default, your config), the download size of a model not downloaded yet, and says when this chat's model loads on the next reply because the console has another one loaded. The picker starts on this chat's model. Press Enter there to keep it, or filter by name or ID and use the arrow keys to choose another. Clearing the filter restores the initial selection. The `[active on backend]` label shows which model is loaded. A model chosen with `/model` or the picker also becomes the default for the next start: it is saved in the active profile (`[profiles.<name>] model`), else as the top-level `model` beside `base_url`, and a note says so. `xlr model use ID` does the same from the command line. `-m` and `XLR_MODEL` are for one run and are not saved; with a URL from `--base-url` or `XLR_BASE_URL` there is no profile to save in, so `/model` changes this session only. In the web client a model switch changes that session only: the default stays as saved on the machine running the daemon. At startup `-m`, `XLR_MODEL` and the saved default are checked the same way; a refused `-m` or `XLR_MODEL` is an error, while a saved default or a resumed session's model that is gone falls back to the backend's default with a note.

Interactive `xlr` opens a fullscreen chat with the current model, backend and tool profile at the top and the editor at the bottom. `chat only` means tools are off. In-memory sessions show `not saved`. Context usage appears at 85% of the context window, with `~` for an estimate. The status line shows elapsed time while a turn is running. The response streams into the conversation. Page Up and Page Down scroll through it, Ctrl+↑/↓ one line, Home (with an empty editor) goes to the start and End returns to the latest text. Ctrl+F finds text in the conversation: Enter or ↑ goes to the older match, ↓ to the newer one, Esc returns to the editor. When idle, the status line shows the context used of the window (`ctx 1.2k/8k`, `~` for an estimate) and the last request's cache reuse. `/copy` copies the last answer (`/copy N` the Nth last) to the clipboard through the terminal (OSC 52, also over SSH; inside tmux set `set-clipboard on`); to select text with the mouse, hold Shift. Ctrl+X Ctrl+E edits the draft in `$VISUAL`/`$EDITOR`. Sent drafts are kept for ↑ and Ctrl+R across runs (the last 1000, in `~/.local/state/xlr/history` on Linux, readable only by you); with `--no-save` they are not written. You can type your next message during a turn and press Enter to send it once the turn ends. Ctrl+C interrupts the active turn and keeps your draft. Slash commands show their results and errors above the editor; a change they make (`/model`, `/tools`, `/lang`, `/thinking`, `/clear`) is also written in the conversation, with its notes, so it stays after the result closes, and the header shows it at once. Warnings (retries, an empty reply) have their own yellow `Warning` label. An unexpected error is named in the conversation (`KeyError: …`) with the path of the log file that keeps its traceback (`~/.local/state/xlr/log/xlr.log` on Linux, rotated at 1 MB); the chat keeps running, and nothing is written over the screen. Page Up and Page Down scroll the result. Esc closes it, and sending another message also returns to the conversation. Model selection and tool approvals open inside the chat. Resuming a session restores its visible questions and answers to the transcript. `/clear` clears the transcript after the runtime clears the session history.

Run `xlr config tools` to see the default profile for new interactive sessions. Use `xlr config tools auto` to enable automatic selection, or choose another profile. This writes `[agent] interactive_tools` to `config.toml`. A fresh installation uses `read`.

A saved session remembers its model, workspace, tool profile, explicit reply language and `/thinking` setting. `xlr -c`, `xlr sessions resume ID` and `xlr attach ID` restore them. Use `--cwd DIR` after moving a workspace, or `-t PROFILE` to override the saved tools. `xlr run --cid ID` uses the same workspace and tools and accepts `--lang`. `/lang auto` saves the choice to mirror the user, even when the configured default is a specific language. Inspect the saved values with `xlr sessions show ID --json` or the active values with `/status`.

In fullscreen chat, `/tools` opens the profile selector. Esc keeps the current profile. For a workspace write, Alt+Y allows that call and Alt+S allows subsequent file edits in the same folder for this chat. Choose **Ask before writes again** in the selector or enter `/tools ask` to restore individual confirmations. Resuming a chat starts with fresh approvals. A folder trusted for this session also works with the local daemon.

Exiting restores the terminal. Use `--no-alt-screen` for a line editor with terminal scrollback, or `--plain-repl` for basic input. Tool calls show as one line with paths relative to `--cwd`, their result indented under them (first lines only; the model sees all of it). In the fullscreen chat Ctrl+O opens the whole output of the latest tool call (←/→ for the others, ↑↓ and PgUp/PgDn to scroll, Esc to close). A resumed session shows its tool calls and results again, not only questions and answers. Code blocks in answers are highlighted by their fence's language, in the terminal's own colours (none with `NO_COLOR`). The fullscreen footer shows the reply duration. `/status` shows context usage, token counts and the percentage of prompt tokens reused when reported. A dash means the backend did not report that count. Token counts are tracked only for the active REPL run and reset on `/clear`.

Each saved turn appends a single JSONL record with the model that answered. `/clear` and `/compact` replace the file atomically. The current version reads older session files. Older versions skip the new turn records. Override the saved model with `xlr sessions resume ID --model MODEL` or `xlr -c --model MODEL`. If a different process modifies or removes an open session, exit and reopen it before submitting another turn.

Use `--no-agent-stream` with `xlr` or `xlr sessions resume` to wait for full agent replies. The interactive agent switches to full replies for the current run if the backend explicitly rejects streaming. Tool approval shows the action and its target. In fullscreen, Alt+Y allows the action, Enter declines and Ctrl+C cancels the turn.

### Global options and exit codes

`--profile/-p`, `--base-url`, `--wait SECONDS` (`XLR_WAIT`, default 30) while the console is busy, `--no-retry`. Read commands take `--json`. Exit codes: `0` ok (also `stopped: asked`, a question back to you), `1` error (also: `run` stopped before an answer, including a reply cut off at `max_tokens` (`stopped: truncated`), text where the turn protocol required a call (`stopped: invalid_reply`) and a conversation with no room left for a reply, `doctor` failed, `discover` found nothing), `2` usage, `3` unreachable, `4` busy, `5` stream cut off.

### Options of `xlr` (REPL) and `xlr run`

| Option | |
| --- | --- |
| `-t/--tools PROFILE` | `none` (plain chat), `read` (default), `edit`, `shell`, `web`, `all`; `auto` = `all` |
| `-m/--model ID` · `--cwd DIR` | Model; folder the tools are confined to (default: current) |
| `--accept-edits` · `--yolo` (run) | Writes in `--cwd` without asking · everything but `deny` and protected paths |
| `--trust` (run) | Tools in `--cwd` for this run without the trust question |
| `-c/--continue` · `--no-save` (REPL) | Continue the last session (`run` also takes `--cid ID`) · keep this run in memory only |
| `--max-steps N` · `--max-tokens N` (run) | Tool rounds (default 8) · reply tokens (default 512; a reasoning model may use up to 1536, thinking included, or a larger `--max-tokens`; never more than the prompt leaves) |
| `--lang CODE` · `--temperature T` · `--system TEXT` (run) | Reply language · sampling · system message (`-t none`) |
| `-o text\|json\|stream-json` · `--stream/--no-stream` (run) | Output format (`json`: one object with `final`, `stopped`, `finish_reason`, `usage`, `trace` (one entry per request: `finish_reason`, its `usage`, `tool_calls`, `empty`) and `warnings`) · token streaming (`-t none`) |

### Environment variables

`XLR_BASE_URL`, `XLR_PROFILE`, `XLR_MODEL`, `XLR_BACKEND` (`xllama`/`openai`/`auto`), `XLR_API_KEY`, `XLR_LANG`, `XLR_WAIT`, `XLR_OFFLINE=1` (no models.dev), `XLR_TRUST=1` (treat the folder as trusted, for scripts and CI), `XLR_TIMEOUT` (seconds, default 300: raise it for long prompts on a slow model).

## Configuration

Resolution order: `--base-url` → `XLR_BASE_URL` → profile (`--profile`/`-p` → `XLR_PROFILE` → `default_profile`) → top-level `base_url` in `config.toml` (platformdirs; on Linux `~/.config/xlr/config.toml`). There is **no** default console address and **no** default model in the code.

```toml
default_profile = "xbox"
language = "it"                      # always reply in Italian; unset = the model mirrors you;
                                     # "system" = OS locale (LC_ALL > LC_MESSAGES > LANG). XLR_LANG, --lang, /lang
timeout_s = 300                      # longest silence while a reply is generated (also per profile; XLR_TIMEOUT)

[profiles.xbox]                      # xllama on the console (backend auto-detected via /health)
base_url = "http://<console-ip>:11434/v1"
model = "lfm25-8b-a1b"
# language = "en"                    # per profile; backend and api_key_env also work top-level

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
# tools = true, reasoning = false, languages = ["en", "it"], temperature = 0.2,
# top_p = 0.9, top_k = 80, repetition_penalty = 1.05 (sent only where the server takes them),
# system_prompt = "...", keep_reasoning = false (true: send reasoning back, e.g. DeepSeek)
# tool_choice_required = false: the server ignores tool_choice "required" (the turn
#   protocol stays off; xlr already knows this for Ollama and for xllama per model)

[models]
database = true                      # false: never fetch models.dev

[agent]
allow_shell = ["git status", "git diff*", "git log*"]  # no ; | & > $ .. ~ or /abs args
sandbox = "auto"                     # run_shell in bubblewrap when it works (Linux); "bwrap" requires it, "off"
sandbox_read = ["~/.local/share/uv"] # extra read-only toolchain paths (not home, not a secret store)
deny = ["*rm -rf*", "write_file:*.lock"]

[trust]
dirs = ["~/Work/my-project"]         # folders where tools run without the first-run question (xlr trust)

[[hooks]]
event = "pre_tool"                   # or "post_tool"; JSON payload on stdin; exit 2 blocks;
                                     # runs in the run's or session's folder; a pre_tool hook
                                     # that cannot start blocks too
matcher = "run_shell"
command = "~/bin/xlr-audit"
```

What xlr knows about a model (context size, tool support, reasoning, languages, sampling) is resolved per field: your `[models."<id>"]` override → what the backend reports (llama.cpp `/props`, vLLM, Ollama `/api/show`, LM Studio, OpenRouter) → [models.dev](https://models.dev) (cached 24 h; `XLR_OFFLINE=1` or `[models] database = false` to skip) → the xllama catalogue (xllama only) → defaults. `xlr model show ID` prints each value with its source. Requests carry the OpenAI sampling fields (`temperature`, `top_p`, `seed`) everywhere; `top_k` and `repetition_penalty` only to an xllama console whose `/health` lists them (xllama ≥ 1.10, [ADR 0002](docs/adr/0002-scalable-structure.md)). `xlr model show` marks a value the backend would ignore. A console that applies per-model sampling itself (xllama ≥ 1.11, `/health` `model_sampling`) gets only your `[models."<id>"]` overrides; `xlr model show` lists its values with their source (`backend (model)` from the model card, `backend (default)` global).

xllama-only commands (`model pull`, `image`, `train`) say so on other backends.

## Tools and permissions

The model runs on the backend; tools run here.

- **Trust:** tools act only in folders you trust. The first run in a folder asks (always / once / no), `xlr trust [PATH]` trusts it ahead of time, `run --trust` for one run; your home directory can also be trusted. For example, `xlr trust ~` covers the home workspace and its ordinary subfolders. File tools still apply their protected-path rules, and the home's hidden entries (`.bashrc`, `.config`, `.kube`…) are neither read nor written: trust such a folder on its own if a task needs it. The shell sandbox requires a narrower working directory.
- **Profiles:** each request offers the chosen profile (`read` by default: `list_dir`, `read_file`, `grep`, `get_current_time`, plus `web_search`/`web_fetch` once `[web]` is configured) with `tool_choice: auto`. Larger sets (`all`, MCP) are trimmed per request with BM25 retrieval to the model's `max_tools`.
- **Context:** each turn starts with an `<environment_context>` block (cwd, git, ISO date with timezone, OS), stored with the turn. The history only grows, so a backend that reuses its cached prompt (llama.cpp, xllama) processes just the new turn.
- **Reasoning:** taken from the API's `reasoning_content` when the server provides it (`/thinking on` shows it). A reasoning model's reply may use whatever the prompt leaves in `n_ctx`, because its thinking counts against the same budget as the answer.
- **Permissions:** reads inside `--cwd` run freely; writes and shell commands ask on a terminal and are **refused** without one. On Linux an allowed command runs in a bubblewrap sandbox (system directories read-only, no home, no host sockets, no network, writes only in `--cwd`; `xlr doctor` shows it).
- **Protected paths:** `.git`, `.xlr` and `.direnv` are never written; secret stores (`.ssh`, `.aws`, `.gnupg`, `.env*`, `.netrc`) are never read or written, and neither are xlr's own config and data directories, in every mode.

### MCP servers

Tools from [MCP](https://modelcontextprotocol.io) servers join the built-in ones (install with `[mcp]`). They are off by default and each server runs only with `enabled = true`:

```toml
[mcp.servers.time]
command = ["uvx", "mcp-server-time"]        # stdio, started and stopped by xlr
env = []                                    # stdio only: variables passed to the server
enabled = true
allow = ["get_current_time"]                # these run without asking; the rest ask
timeout_s = 30                              # per call

[mcp.servers.github]
url = "https://api.githubcopilot.com/mcp/"  # Streamable HTTP
bearer_token_env = "GITHUB_TOKEN"           # the token stays in the environment; https only
tools = ["search_issues"]                   # register only these
enabled = true
```

`xlr mcp ls` connects and lists what each server offers, and names any entry in `tools` or `allow` the server does not have (also a warning at start). MCP tools are added to any profile except `none`, and per-turn retrieval keeps the request within the model's `max_tools`. Permission rules name them `server.tool`, so `deny = ["github.create_*"]` works. A tool whose name clashes with another one is exposed as `server_tool`. Server stderr goes to `<cache>/xlr/mcp/<name>.log`.

### Web tools

Once your config has a `[web]` table (even an empty one), `web_search` and `web_fetch` join the `read` (default), `edit` and `shell` profiles; `web_search` only with a `search` provider. `in_profiles = false` keeps them on request: `-t web` (or `/tools web`) and `all` always have them. They run on this machine:

```toml
[web]
search = "searxng"                         # or "brave"; omit it for web_fetch only
searxng_url = "http://<searxng-host>:8888"  # your instance, with json in search.formats
# brave_api_key_env = "BRAVE_API_KEY"      # Brave Search API; the key stays in the environment
allow_search = false                       # true: searches run without asking
allow_domains = ["docs.python.org", "*.wikipedia.org"]  # fetched without asking
max_bytes = 2000000                        # largest page read
# in_profiles = false                     # web tools only with -t web / all

[daemon]                                # xlr daemon start (optional [daemon] extra)
# port = 8434
# approval_timeout_s = 300              # an unanswered tool approval is denied after this
# idle_close_s = 1800                   # close a session unused this long (stops its MCP servers); 0 never, else ≥ 60
# allowed_hosts = ["pc.local"]          # names clients use with --allow-lan (needed for 0.0.0.0)
```

- `web_search` asks before each query (it leaves your machine) unless `allow_search`.
- `web_fetch` runs without asking only for a URL that is in the conversation (you typed it, or `web_search`/`web_fetch` returned it) on an `allow_domains` host; anything else asks and says when the URL is new. It reaches public internet addresses only (never this machine, the console or your LAN). Details in [`SECURITY.md`](SECURITY.md).
- A page comes back as the passages that best match the call's `query`, within the 1500-character tool result, not as a model summary.
- On LFM2.5-1.2B the two extra tools made no measurable difference to the eval ([`docs/ROADMAP.md`](docs/ROADMAP.md)).
- Pages that need JavaScript or a login: use an MCP browser server (for example Playwright's) through `[mcp.servers]`.

## Measuring a model

Before relying on a model, measure it: `xlr model eval [ID] --save`, then `--compare <report>` after a change.

- `--repeat N` runs every case N times (trial t sends `--seed` + t). The report gives the pass rate with a 95% interval and, with N > 1, how many cases passed every trial. A single run of the suite moved by ±4–6 cases on a small model (measured when it had 126), so compare with `--repeat 3` or more.
- `--compare` pairs the two reports case by case: it prints the change in pass rate on the common cases with its interval, how many cases got better or worse (with a sign test), and **within noise** when the interval includes zero. Cases are listed as fixed or broken only when their pass rate moved by at least half.
- `prompt_tokens_cached` is how much of the prompt the backend reused from its cache, when it reports `usage.prompt_tokens_details.cached_tokens` (llama.cpp, OpenRouter, xllama with #595; vLLM only with `--enable-prompt-tokens-details`, and some versions return it empty). Otherwise it says n/a. `completion_tokens_reasoning` is the share of generated tokens spent thinking, when the backend reports `reasoning_tokens` (xllama #585).
- `--suite task` runs multi-step tasks instead (fix a failing test or a crash, rename across files, add a test, answer about a project) in a fresh copy of a small fixture project, with writes and commands allowed there; commands, and the harness's checks afterwards, run only in the bubblewrap sandbox (needs `bwrap`). A case passes when the harness's own verify commands pass on the folder the run left (`task_verified`), only the files the task allows changed (`task_scoped`) and the run ended with an answer (`task_finished`); an answer about a project must come after reading it; `median_steps` says how many requests it took. Reports are saved as `<model>-task-<variant>-….json`.
- `--variant` changes the harness (`extra-tools` adds 12 MCP-style tools to every case, `web` the web tools; `xlr model eval --help` lists all), `--only CATEGORY` runs one category; `retrieval_recall` says how often BM25 kept the tool the case needs.

Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#measuring).

## Security

The xllama LAN API is **plain HTTP with no authentication**, to be used only on a **trusted LAN** or through a **private tunnel**. Keep the app in the foreground; the listener is not a background service.

Off-LAN access belongs on a **private tunnel** (Tailscale, SSH port-forward, or similar). **Never** expose the console port to the internet.

The local daemon (`xlr daemon start`) runs tools as you. It listens on loopback unless you pass `--allow-lan` (an IP address, an existing token, never a public address; `0.0.0.0` listens everywhere, public addresses included, and needs `[daemon] allowed_hosts`), and it has no TLS: keep it on a trusted LAN or behind a tunnel.

See [`SECURITY.md`](SECURITY.md).

## Docs

- [`docs/MISSION.md`](docs/MISSION.md) — why this client exists
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — components, data flow, compatibility
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — what is done and what is next
- [`docs/adr/`](docs/adr/) — architecture decisions (0001: local runtime daemon)
- [`SECURITY.md`](SECURITY.md) — threat model, what each tool can reach
- [`CHANGELOG.md`](CHANGELOG.md) — changes per release
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — development setup

The LAN API contract lives in [xllama `docs/api-endpoint.md`](https://github.com/gianlucamazza/xllama/blob/main/docs/api-endpoint.md).

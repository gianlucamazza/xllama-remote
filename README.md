# xllama-remote (`xlr`)

<img src="https://raw.githubusercontent.com/gianlucamazza/xllama-remote/main/docs/media/social-xllama-remote.png" alt="xllama-remote: a terminal client for the xllama LAN API. Independent project, not affiliated with or endorsed by Microsoft." width="800">

xllama-remote is a command-line client, terminal UI, and agent harness for the [xllama](https://github.com/gianlucamazza/xllama) LAN API. xllama runs local language models on Xbox Series X|S consoles in Developer Mode. With `xlr` you use that API from a laptop, a phone, or a script on a trusted network: inference stays on the console; when the model proposes a tool call, `xlr` runs it on your computer, and only with your permission.

The command is `xlr`. It can also talk to other OpenAI-compatible servers. There is no console address baked into the client.

The xllama LAN API is **plain HTTP with no authentication**. Use it only on a **trusted LAN** or a **private tunnel**. Never expose it to the internet. See [Security](#security).

Why the client exists: [`docs/MISSION.md`](docs/MISSION.md).

## Install

Requires Python 3.11 or newer.

### From PyPI

```bash
uv tool install xllama-remote            # puts `xlr` on PATH
uv tool install 'xllama-remote[daemon]'  # extras combine: [daemon,mcp,web,voice]
pipx install xllama-remote
uvx --from xllama-remote xlr doctor      # one-off run, nothing installed
pip install xllama-remote                # inside a venv you manage
```

The PyPI name is `xllama-remote` and the command is `xlr`, so `uvx` needs `--from`.

Optional extras: `mcp` is the MCP client, `web` is HTML extraction for `web_fetch` (trafilatura), `daemon` is the local runtime daemon (Starlette, Uvicorn). `voice` is microphone input for the terminal UI (sounddevice; on Linux it also needs the PortAudio library, e.g. `pacman -S portaudio` or `apt install libportaudio2`). The `eval` extra adds lingua, used by the eval suite's `language_match` check.

To upgrade: `uv tool upgrade xllama-remote` or `pipx upgrade xllama-remote`.

### From git

The latest `main`, with [uv](https://docs.astral.sh/uv/) or [pipx](https://pipx.pypa.io/):

```bash
uv tool install git+https://github.com/gianlucamazza/xllama-remote.git
uv tool install 'xllama-remote[daemon] @ git+https://github.com/gianlucamazza/xllama-remote.git'
pipx install git+https://github.com/gianlucamazza/xllama-remote.git
```

### For development

From a clone:

```bash
uv sync --group dev --all-extras
uv run xlr --help
```

### Shell completion

```bash
xlr --install-completion   # bash, zsh, fish or PowerShell: detects your shell; restart it after
xlr --show-completion      # print the script instead, to install it yourself
```

Completion needs `xlr` on PATH (`uv tool install` or `pipx`), so it does not apply to a `uvx` one-off run.

## Quickstart

On the console, with xllama sideloaded and running in the **foreground** in Developer Mode, enable **Settings → LAN API** (off by default). The panel shows the base URL in the form `http://<console-address>:<port>/v1`. The default port is **11434**.

```bash
xlr config profile add console http://<console-address>:11434 --default
# or let xlr find it on this network:
xlr discover --save
xlr doctor                       # config, TCP, /health, models, a 1-token chat
xlr                              # interactive terminal UI (tools: read)
xlr run "quali file ci sono qui?"
git diff | xlr run -t none "Write a commit message for this diff:" -
xlr model ls
```

<img src="https://raw.githubusercontent.com/gianlucamazza/xllama-remote/main/docs/media/xlr-run-stream.gif" alt="xlr run streaming a one-shot reply in the terminal (xlr run -t none --stream)." width="720">

## Commands

| Command | What it does |
| --- | --- |
| `xlr` | Interactive terminal UI (sessions are saved unless `--no-save`) |
| `xlr run TASK…` | One task; `-` inserts stdin. Saved only with `--save`; `-c` / `--cid ID` continue a session |
| `xlr sessions ls\|show\|rm\|resume` | Saved conversations |
| `xlr model ls\|show\|use\|pull\|eval` | Backend models: list, inspect, set the default, pull, or run the tool-use eval suite |
| `xlr embed` · `xlr image` | Embeddings · image generation |
| `xlr transcribe clip.wav` | Speech to text on the console (Whisper; WAV PCM16, ≤30 s) |
| `xlr train status\|prefs` | On-device training snapshot · preference samples |
| `xlr train capture\|experiences\|send` | Record a finished turn with its evidence (your rating, or a check command xlr runs) in a local ledger · list it · send chosen candidates to the console |
| `xlr config show\|set\|use\|tools\|profile add\|rm\|ls` | Console address, named profiles, and the tool profile new interactive sessions start with |
| `xlr doctor` · `xlr health` | Step-by-step reachability check · liveness |
| `xlr discover [--save]` | Find consoles on this network |
| `xlr trust [PATH]` | Allow tools in a folder without asking each time |
| `xlr mcp ls` | Configured MCP servers and their tools |
| `xlr daemon start\|status\|token` | Local runtime daemon (needs the `[daemon]` extra). Default listen address: `http://127.0.0.1:8434/` |
| `xlr attach [ID]` | Attach the terminal UI to a session on a running daemon |

`xlr --help` and `xlr <command> --help` list options, environment variables, and exit codes.

<img src="https://raw.githubusercontent.com/gianlucamazza/xllama-remote/main/docs/media/xlr-help.png" alt="The xlr --help page of xlr 0.13.1, including the project disclaimer, the LAN-trust note and the shell-completion hint." width="600">

### Terminal UI

`xlr` with no subcommand opens the interactive terminal UI. Enter sends the prompt, Alt+Enter inserts a newline, and Tab completes slash commands. Fullscreen chat shows text as it streams and formats the finished reply as Markdown. Use `xlr --plain-repl` for a basic prompt (also used automatically when streams are redirected, or with `TERM=dumb`). `--no-alt-screen` keeps the line editor and renders the final Markdown in the terminal scrollback.

**Voice input.** With the `voice` extra, Ctrl+G (or `/voice`) records from the microphone and the status line shows the time. Enter or Ctrl+G stops, the console transcribes the clip with its Whisper model, and the text lands in the draft for you to read and send; Esc discards it. A clip is at most 30 s, is kept only in memory, and nothing is recognized locally. `/voice ID` picks the speech model; the default is the first one downloaded (`xlr model pull whisper-base-cpu-fp32`). The language is the reply language set with `/lang`, if any. For a file, use `xlr transcribe clip.wav`.

<img src="https://raw.githubusercontent.com/gianlucamazza/xllama-remote/main/docs/media/xlr-tui-conversation.gif" alt="The xlr full-screen terminal UI in a conversation with a model on the console: a bullet list of three Paris landmarks streams in and renders as Markdown, two follow-up questions build on it, and /history lists the three exchanges." width="720">

### Configuration

There is no default console address in the client. The address is taken from `--base-url`, then `XLR_BASE_URL`, then a named profile, then `base_url` in `config.toml`.

```toml
default_profile = "console"

[profiles.console]
base_url = "http://<console-address>:11434/v1"
```

`xlr` also accepts a profile for another OpenAI-compatible server. Commands that exist only on xllama (`model pull`, `image`, `train`) say so when the backend does not provide them.

## Use with other tools

The console's LAN API is OpenAI-compatible at `http://<console-address>:<port>/v1`. A tool that lets you set an OpenAI-compatible base URL can point there. The API has no authentication: if the tool insists on a key, any placeholder works and is not checked.

- **Model id.** Take it from `xlr model ls`. The list and the terminal and web pickers show catalogue suggestions when available. `xlr model ls --json` includes the optional `suggestion` label. Suggestions leave your saved choice unchanged.
- **Context size.** `xlr model show <id>` prints it (the console reports `n_ctx`). With a small context window, a large system prompt and many tool definitions may not fit. That is a limit of the model setup, not something a client setting fixes.
- **One compute slot.** A second request sent straight to the console at the same time gets `503 busy`. Tools that retry on 503 cope; others show an error. `xlr` itself retries for `--wait` seconds (30 by default). Through the local daemon (`xlr daemon start`), a new turn of another session waits for the console instead, for up to `[daemon] queue_wait_s` (300 s by default; `0` keeps the immediate `503 busy`); the daemon answers `503 busy` only when its queue is full (4 waiting turns).
- **Trusted LAN only.** The same rule applies as for `xlr`: see [Security](#security).

Step-by-step setups for specific tools will be added after they have been tried against a console.

## Tools

`xlr run` and the terminal UI execute tool calls that the model proposes. Those tools run on your computer, inside a permission engine: writes and shell commands ask first, work is confined to the session folder, and on Linux `run_shell` can run inside a bubblewrap sandbox. Use `--yolo` only in a throwaway container or VM.

The local daemon (`xlr daemon start`) runs the same tools as your user. By default it listens only on loopback and every request needs a bearer token. Putting it on another interface requires `--allow-lan`, an address, and a token that already exists. It has no TLS: keep it on a trusted LAN, or reach it through a private tunnel.

Details: [`SECURITY.md`](SECURITY.md).

## Security

The xllama LAN API is **plain HTTP with no authentication**. Use it only on a **trusted LAN** or through a **private tunnel**. Never expose it to the internet.

Enable **Settings → LAN API** only on a network you trust. Keep xllama in the foreground while the listener is on: it is not a background service, and it is off by default. `xlr` does not add a password, TLS, or an API key. The API has none.

If the computer running `xlr` is not on that LAN, point `xlr` at a private tunnel you control (for example an SSH port-forward). Do not publish the console port.

See [`SECURITY.md`](SECURITY.md).

## Docs

- [xllama](https://github.com/gianlucamazza/xllama) — the console app (sideload a release from that repository)
- [xllama `docs/api-endpoint.md`](https://github.com/gianlucamazza/xllama/blob/main/docs/api-endpoint.md) — the LAN API contract
- [`docs/MISSION.md`](docs/MISSION.md) — why this client exists
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — components, data flow, compatibility
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — what is done and what is next
- [`docs/adr/`](docs/adr/) — architecture decisions
- [`SECURITY.md`](SECURITY.md) — threat model, what each tool can reach
- [`CHANGELOG.md`](CHANGELOG.md) — changes per release
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — development setup

## Disclaimer

Independent project, not affiliated with, nor authorized, sponsored, or approved by, Microsoft or Ollama Inc. Xbox, Xbox Series S and Xbox Series X are trademarks of the Microsoft group of companies. All other trademarks are the property of their respective owners.

Maintained by Gianluca Mazza, Independent AI consultant.

## License

MIT License. Copyright (c) 2026 Gianluca Mazza. See [`LICENSE`](LICENSE).

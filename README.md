# xllama-remote (`xlr`)

Thin remote command-line client for [xllama](https://github.com/gianlucamazza/xllama): local LLM inference on Xbox Series X|S. `xlr` talks to the console's OpenAI-compatible LAN API from a laptop, phone, or script. It does not run models itself. Independent project, not affiliated with or endorsed by Microsoft.

This repository is **private** and **early**. The CLI is named `xlr` on purpose. Do not confuse it with `xllama-cli`, which is the host-inference binary in the xllama repo.

Maintained by Gianluca Mazza, Independent AI consultant.

**License: TBD (private)**

## Mission

Use xllama on the console from other devices on a trusted network, without copying inference code into this client. `xlr` is a thin HTTP front-end: it follows the xllama LAN API contract, stays safe by default (no baked-in console address, no authentication because the API has none), and leaves generation on the Xbox.

## Status

Early private scaffold. MVP commands work against a mocked API in CI. Later slices (pull, embeddings, images, preferences, training status, interactive REPL) are listed in [`docs/ROADMAP.md`](docs/ROADMAP.md), not implemented here.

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
xlr config --set http://<console-ip>:11434/v1
xlr models
xlr chat "Say hello in one short sentence."
xlr chat --stream "Say hello in one short sentence."
```

`--model` selects a catalogue id from `xlr models`. If you omit it, the console uses its own default. `--max-tokens` defaults to 512, matching the LAN API.

## Config

The OpenAI-compatible base URL is resolved in this order:

1. `--base-url` on the command
2. environment variable `XLR_BASE_URL`
3. `config.toml` in the user config directory (via platformdirs; on Linux typically `~/.config/xlr/config.toml`)

There is **no** default console address in this project. If nothing is set, `xlr` tells you how to set one.

```bash
xlr config                          # show the resolved URL and its source
xlr config --set http://<console-ip>:11434/v1
xlr --base-url http://<console-ip>:11434/v1 models
```

Host and port alone (`http://<console-ip>:11434`) are accepted; `xlr` appends `/v1`.

## Commands (MVP)

| Command | API | Notes |
| --- | --- | --- |
| `xlr config` | (local) | Show or `--set` the base URL |
| `xlr models` | `GET /v1/models` | Marks the loaded model with `[active]` |
| `xlr chat "prompt"` | `POST /v1/chat/completions` | `--stream` parses SSE `chat.completion.chunk` until `data: [DONE]` |

Chat options: `--model`, `--max-tokens` (default 512), `--temperature`, `--system`.

## Security

The xllama LAN API is **plain HTTP with no authentication**, to be used only on a **trusted LAN** or through a **private tunnel**. Keep the app in the foreground; the listener is not a background service.

Off-LAN access belongs on a private tunnel (Tailscale, SSH port-forward, or similar). **Never** expose the console port to the internet.

See [`SECURITY.md`](SECURITY.md).

## Docs

- [`docs/MISSION.md`](docs/MISSION.md) — why this client exists
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — components, data flow, compatibility
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — MVP vs later slices
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — development setup

The LAN API contract lives in [xllama `docs/api-endpoint.md`](https://github.com/gianlucamazza/xllama/blob/main/docs/api-endpoint.md).

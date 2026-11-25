# Architecture

`xllama-remote` is a Python package with a console script `xlr`. Inference stays on the console. This process is an HTTP client.

## Components

| Module | Role |
| --- | --- |
| `config` | Resolve the OpenAI-compatible base URL |
| `client` | Typed httpx client for the LAN API |
| `sse` | `data:` frames until `data: [DONE]` |
| `errors` | Map transport and HTTP failures to plain-English messages |
| `cli` | Typer app: `config`, `models`, `chat` |

Libraries: `httpx` (sync and streaming), `typer`, `rich`, `platformdirs`. Python 3.11 or newer.

## Data flow

```mermaid
flowchart LR
  User[User or script] --> CLI["xlr CLI"]
  CLI --> Config[Config resolver]
  Config --> Client[HTTP client]
  Client --> LAN[xllama LAN API]
  LAN --> Session["xllama Session on the console"]
```

1. `xlr` resolves a base URL (flag, env, or config file).
2. The client calls `GET /v1/models` or `POST /v1/chat/completions` relative to that `/v1` root.
3. The console listener (foreground only, opt-in, default off) runs the request on the process-wide Session.
4. Non-stream chat returns one JSON `chat.completion`. Streamed chat is SSE: `chat.completion.chunk` events, then `data: [DONE]`.
5. Errors are mapped before anything is printed as a successful reply.

Requests use plain HTTP and send no authentication header.

## Config precedence

1. `--base-url`
2. `XLR_BASE_URL`
3. `config.toml` in the platform user config directory (`platformdirs`, app name `xlr`)

No built-in host, IP, or hostname. Missing configuration is an error, not a fallback to localhost.

A URL that is only scheme, host, and port gets `/v1` appended. The documented default **port** is 11434; that is documentation, not a hidden default target.

## Error model

| Condition | Typical cause | Client type |
| --- | --- | --- |
| Connection refused / connect timeout | App not in the foreground, or LAN API off | `ApiUnreachableError` |
| HTTP 503, `error.message` `busy` | Another LAN request, UI turn, image job, or training holds the slot | `ApiBusyError` |
| HTTP 404, model not on console | Id is not a servable `LocalState\models\<id>` (and not the resident model) | `ModelNotFoundError` |
| Other HTTP / SSE `{"error":...}` | Validation, generation failure, and similar | `ApiError` |

OpenAI-compatible routes return `{"error":{"message":"...","type":"xllama_error"}}`. `code` and `param` are optional (they matter more on tool-proposal failures in xllama 1.8.0.0).

## Versioning and compatibility

`xlr` tracks **xllama LAN API v1** as documented in xllama `docs/api-endpoint.md`.

- Base: `http://<host>:<port>/v1`, default port 11434, plain HTTP, no auth.
- MVP uses `GET /v1/models` and `POST /v1/chat/completions`.
- Streamed **plain chat** is SSE on both 1.7.0.0 and 1.8.0.0.
- Streamed **tool proposals** differ: 1.7.0.0 returns one JSON completion; 1.8.0.0 returns SSE after generation and parse. `xlr` selects the parser from `Content-Type` (`text/event-stream` vs JSON). Tool calling is not an MVP command; the branch exists so a later slice does not guess the wire format.
- New xllama endpoints get new `xlr` commands. Existing commands should not change their meaning to chase extras.

When the API contract and this client disagree, the xllama docs win. Do not encode benchmark numbers or console addresses here.

## Out of scope

- Inference, token sampling, GGUF/ONNX loading
- Anything named `xllama-cli`
- Model conversion, MSIX packaging, or the on-console UI
- Ollama native `/api/chat` (xllama does not implement it)
- Exposing the console port on the public internet
- Baking a default console address into the client

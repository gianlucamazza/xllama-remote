# ADR 0001: a local runtime daemon (HTTP+SSE)

- **Status:** accepted (architecture and policy); the points marked *proposal* are this ADR's defaults, and the implementing issue may change them.
- **Date:** 2026-11-26
- **Issues:** #38 (this ADR), #39–#47 (implementation)

## Context

The agent loop, the JSONL sessions, MCP and tool approvals all live in the CLI process (`harness/agent.py`, `harness/sessions.py`, `harness/mcp.py`, `cli/common.py`). The [mission](../MISSION.md) is to use the console "from a laptop, a phone, or a script". A phone cannot resume a session today and leave the tools running on the PC under the user's permission.

The console has one compute slot. Quoting the xllama LAN API contract (`docs/api-endpoint.md`, «Concurrency»): `Session::generate()` is single-slot; a request arriving while another is active gets **HTTP 503** `busy`; "the permit stays held until the last SSE event, and is released if the client disconnects mid-stream". This client retries a 503 only before a reply starts ([ARCHITECTURE](../ARCHITECTURE.md), «Single slot»).

## Options

- **A. One session per daemon.** Simplest, but a phone and a laptop could not keep two conversations.
- **B. Several open sessions, one controller each, turns serialized.** *Chosen.*
- **C. Several clients on one session** (a controller plus watchers, take-over). *Deferred:* it needs fan-out, a hand-over protocol and rules for approvals with more than one viewer. Nothing in B prevents adding it later.

## Decision

1. **Architecture B.** The daemon can keep several conversations open. Each has at most one **controller**: the client that posts messages, uses session controls and answers approvals. A second controller on the same session gets `409` until the first disconnects. Turns run under a **process-wide generation lock**: at most one console request at a time. The console's own 503 is not the only guard, because interleaving would also throw away prefix reuse.
2. **Transport:** HTTP plus Server-Sent Events, with no WebSocket in v1. The server is Starlette/Uvicorn behind an optional `[daemon]` extra. When the extra is missing, the command fails with an install hint, as MCP does.
3. **Bind:** loopback by default. A non-loopback bind needs `--allow-lan` (#45). Off-LAN access is a private tunnel, never a public port.
4. **Token:** a bearer token is always required, on loopback too. It is created at first start. Without a valid token the reply is `401`.
5. **Auto-attach:** when a live daemon is running, `xlr`, `xlr run`, `xlr sessions resume` and `xlr attach` go through it. `--no-daemon` forces the in-process path. With no daemon running, everything works as today, and the CLI never starts a daemon by itself.
6. **Thin web client** in this series (#46, #47), served by the daemon on the same origin.
7. **Honesty.** The daemon protects *its own* endpoint. It does not add authentication, TLS or anything else to the xllama API, which stays plain HTTP without auth ([SECURITY](../../SECURITY.md)), and nothing may claim otherwise.
8. **Compatibility.** Same JSONL format and the same permission rules: deny when nobody can answer, and `--yolo`/`--accept-edits` never override `deny`, protected paths or the sandbox. Architecture only; no third-party code copied.

## Defaults this ADR proposes

These come from reviewing the issues against `main` (b458a06); see the comments on #38–#47.

- **Status codes.**
  - `409`: this session already has a turn running or a controller. Do not retry.
  - `503` with `Retry-After` and `{"busy_session": "<id>"}`: the process-wide lock is held. Retry later.
  - `401`: bad or missing token. `404`: unknown session.
- **Token file and endpoint hardening.**
  - The token lives in a `0600` file under the platform config dir; there is no OS keyring in v1 (one more dependency, and it fails on headless sessions). `xlr daemon token --rotate` replaces it.
  - Tokens are compared with `hmac.compare_digest`.
  - A `Host`/`Origin` allowlist (loopback names, plus the bound address with `--allow-lan`) stops DNS rebinding.
  - The token is never accepted in the query string, and never logged.
- **Web page.** `Content-Security-Policy: default-src 'self'` with no inline script, and `Referrer-Policy: no-referrer`. The token sits in `sessionStorage`, so an XSS would read it.
- **Working directory per session.** The session header gets a `cwd` field, written at creation. Trust, sandbox and permissions use it. Old sessions without it keep the CLI's `--cwd`. The daemon refuses to run tools on such a session until one is set.
- **`SessionRuntime` (#39)** owns the per-conversation state:
  - model switch (`harness/model_choice`), the tool profile, compaction and the environment block, the reply-language note, hooks;
  - one `McpHub` per session;
  - a cancel token.

  The REPL keeps only rendering and keys.
- **Threads.** `XllamaClient` and `Agent.run` are synchronous. Each running turn gets a worker thread, and events reach the ASGI loop through a thread-safe queue. An approval blocks the worker on a future that the HTTP handler resolves. Cancellation is cooperative: the cancel token is checked between agent steps and stream events, and replaces `KeyboardInterrupt`, which cannot be raised into a worker.
- **Resumable events.** Each SSE event carries `id: <turn>-<seq>`. The current turn's events are buffered and replayed from `Last-Event-ID`. A pending `approval` is sent again on reconnect.
- **Approval timeout:** 300 s, configurable. On expiry the call is denied, and the reason goes in the `denied` event.
- **Session ownership.** The daemon state file (pid, bind, port, token path) also lists the open session ids. `--no-daemon` refuses those ids. The store's revision check ("changed on disk") stays as the safety net: the store lock is held only during writes and records no owner.
- **The lock and cancellation.** The generation lock is released when the console request returns, not when a client cancels. A streamed tool proposal keeps the console busy until generation ends (an open xllama issue: the server notices a gone client only on the plain chat path).

## Consequences

- **Gained:** sessions survive the terminal. A phone on the LAN can continue a conversation while tools still run on the PC and still ask first.
- **Cost:** a long-running process that can run tools as the user. `SECURITY.md` and `ARCHITECTURE.md` describe it once the code lands (#40, #45), not before.
- **Unchanged:** the CLI without a daemon, the console API contract, and the session file format, which only gains an optional `cwd`.

# ADR 0001: a local runtime daemon (HTTP+SSE)

- **Status:** implemented (#49, #50, #52, #55, #58, #61, #62, #64; 2026-11-27). The items under «Defaults this ADR proposes» were proposals; where an implementing issue changed one, an *Amended in #…* note (the issue's number) says so next to it. Follow-ups: #67–#72.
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

1. **Architecture B.** The daemon can keep several conversations open. Each has at most one **controller**: the client that posts messages, uses session controls and answers approvals. A second controller on the same session gets `409` until the first one's lease ends (see «Controller lease»). A **process-wide generation lock** allows at most one console request at a time (see «Generation lock» for its scope). The console's own 503 is not the only guard: xlr retries a 503 only before a reply starts.
2. **Transport:** HTTP plus Server-Sent Events, with no WebSocket in v1. The server is Starlette/Uvicorn (or equivalent) behind an optional `[daemon]` extra. When the extra is missing, the command fails with an install hint, as MCP does.
3. **Bind:** loopback by default. A non-loopback bind needs `--allow-lan` (#45). Off-LAN access is a private tunnel, never a public port.
4. **Token:** a bearer token is always required, on loopback too. It is created at first start and stored as described under «Token file and endpoint hardening». Without a valid token the reply is `401`.
5. **Auto-attach:** when a live daemon is running, `xlr`, `xlr run`, `xlr sessions resume` and `xlr attach` go through it. `--no-daemon` forces the in-process path. With no daemon running, everything works as today, and the CLI never starts a daemon by itself.
6. **Thin web client** in this series (#46, #47), served by the daemon on the same origin.
7. **Honesty.** The daemon protects *its own* endpoint. It does not add authentication, TLS or anything else to the xllama API, which stays plain HTTP without auth ([SECURITY](../../SECURITY.md)), and nothing may claim otherwise.
8. **Compatibility.** Same JSONL format and the same permission rules: deny when nobody can answer, and `--yolo`/`--accept-edits` never override `deny`, protected paths or the sandbox. Architecture only; no third-party code copied.

## Defaults this ADR proposes

These come from reviewing the issues against `main` (b458a06) and from an independent review of this ADR; see the comments on #38–#47. Where a default changes an issue's text, it says so.

- **Generation lock** (*done in #44:* `daemon/gate.ConsoleGate`, the console client's `compute_gate`). The lock is held **per console request**, not per turn: a turn waiting 300 s on an approval must not block every other session. A turn that is already running and reaches its next step while another session holds the lock **waits in FIFO order**. Only a *new* `POST …/messages` arriving while the lock is held gets `503`. The lock is released when xlr's request to the console ends, including when xlr closes it on cancel. A streamed tool proposal can keep the console busy after that close (xllama#594: the server notices a gone client only on the plain chat path). The next request then meets the console's 503, which xlr already retries before a reply starts. Prefix reuse is kept when the same session runs its turns back to back; interleaved sessions pay a re-prefill, which is the cost of B.
  *Amendment (2026-12-01): new turns queue.* A new turn arriving while another session holds the lock now waits in the same FIFO, for its first console request only, up to `[daemon] queue_wait_s` (default 300; 0 disables the queue), with `queue` events giving its place; at most 4 new turns wait at once. `503 busy` now means the queue is full or the wait is disabled.
- **Controller lease** (*done in #44:* taken by the client that posts a turn or opens its stream, held while it streams, while its turn runs and for the grace after; a client without the header is `anonymous`). Every client sends a random client id (`X-Xlr-Client`, generated once per CLI process or browser tab). The first client to open `GET …/events` on a session takes the controller lease. The open SSE stream renews it with a keepalive comment every 15 s. The lease ends when the stream closes or a keepalive write fails, and a half-open connection fails within two keepalives. The same client id can re-attach at once and take its own lease back. Another id gets `409` while the lease lives.
- **Status codes**, which settle #44's "409/503". Every error has one shape, `{"error": {"code": "<code>", "message": "<text>", ...}}` (the OpenAI style the xllama API uses too), with extra fields where noted:
  - `409`, code `turn_running`, `controller_attached` or `approval_resolved`. Do not retry.
  - `503` with `Retry-After`, code `busy` and `"busy_session": "<id>"`: a new turn while the generation lock is held. Retry later. Since the 2026-12-01 amendment («Generation lock»): only when the queue is full or `queue_wait_s = 0`, with `"queue_full"` saying which.
  - `401` with `WWW-Authenticate: Bearer` (`unauthorized`): bad or missing token. `403` (`forbidden_host`): failed `Host`/`Origin` check. `400` (`duplicate_header`): `Host`, `Origin` or `Authorization` sent twice.
  - `404`: unknown session or approval id.
- **Token file and endpoint hardening.**
  - *Proposal:* the token lives only in a `0600` file under the platform config dir, with no OS keyring in v1 (one more dependency, and it fails on headless sessions). This narrows the "file or OS keyring" wording of #38, #40 and #43. The owner confirms when #40 lands.
  - `xlr daemon token --rotate` replaces the token.
  - Tokens are compared with `hmac.compare_digest`, are never accepted in the query string, and are never logged.
  - `Host` is always checked against `allowed_hosts`. That list holds the loopback names by default; with `--allow-lan`, the bound address and any names the user adds (`pc.local`, a tailnet name) also count, and a wildcard bind requires an explicit list. A request without `Origin` (CLI, scripts) is accepted. A request with `Origin` must match an allowed host. This stops DNS rebinding and cross-site calls.
- **Web page.**
  - Headers: `Content-Security-Policy: default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'`, with no inline script, plus `Referrer-Policy: no-referrer` and `X-Content-Type-Options: nosniff`. The page has an Allow button, so it must not be framable. The token sits in `sessionStorage`, so an XSS would read it.
  - The page reads events with `fetch()` and a `ReadableStream`, not `EventSource`: `EventSource` cannot send `Authorization`, and the token must not go in the URL. The page sends `Last-Event-ID` itself.
- **Working directory per session.** The session header gets a `cwd` field, written at creation. Trust, sandbox and permissions use it. Old sessions without it keep the CLI's `--cwd`. The daemon refuses to run tools on such a session until one is set.
  - Today `Session.rewrite()` writes the header from fixed fields only, and the loader reads only `model`/`created`. So #39 must make both keep header keys they do not know; otherwise an older xlr's `/clear` or `/compact` would drop `cwd`.
- **`SessionRuntime` (#39)** owns the per-conversation state:
  - model switch (`harness/model_choice`), the tool profile, compaction and the environment block, the reply-language note, hooks;
  - one `McpHub` per session;
  - a cancel token.

  The REPL keeps only rendering and keys.
- **Threads and cancel.** `XllamaClient` and `Agent.run` are synchronous. Each running turn gets a worker thread, and events reach the ASGI loop through a thread-safe queue. An approval blocks the worker on a future that the HTTP handler resolves. Cancel sets the cancel token, which is checked between agent steps, before each tool call and on every line a streamed reply sends. *Amended in #41:* the response is not closed from the cancelling thread (closing a socket does not reliably wake a blocked read on another thread); instead xllama's SSE keepalives, sent every few seconds also during a prefill, bound the wait, and the worker closes the reply itself. In process, the REPL keeps Ctrl-C.
- **Resumable events.** Each SSE event carries `id: <epoch>.<turn>-<seq>` (*amended in #41:* a random epoch per daemon start, and turns counted across the daemon, so an id kept from before a restart never matches). The daemon buffers only the current turn's events. When `Last-Event-ID` names the current turn, the stream replays from the next seq. When it names an earlier turn, or is missing, the client fetches `GET /v1/sessions/{id}` and the stream replays the current turn from seq 0.
- **Approvals across a disconnect.** This amends "disconnect → deny" in #42 and #47. When the controller's stream drops while an approval is pending, the approval stays pending for a **30 s reconnect grace**, still inside the timeout. If the same client id reconnects, the `approval` event is sent again; otherwise the call is denied. *Amended in #42, #44:* the grace runs from when the last reader left the turn; only the controller's streams exist while it is attached, so only the controller answers. The **approval timeout** is 300 s, configurable, and denies on expiry. Every deny carries its reason in the `denied` event. An answer to an approval that is already resolved gets `409 approval_resolved`.
- **Session ownership.** The daemon state file (pid, bind, port, token path) also lists the open session ids. `--no-daemon` refuses those ids. The store's revision check ("changed on disk") stays as the safety net: the store lock is held only during writes and records no owner.

## Consequences

- **Gained:** sessions survive the terminal. A phone on the LAN can continue a conversation while tools still run on the PC and still ask first.
- **Cost:** a long-running process that can run tools as the user. `SECURITY.md` and `ARCHITECTURE.md` describe it once the code lands (#40, #45), not before.
- **Unchanged:** the CLI without a daemon, the console API contract, and the session file format, which only gains an optional `cwd`. An xlr from before #39 that rewrites a daemon-created session drops that field. The daemon then refuses tools there until `cwd` is set again.

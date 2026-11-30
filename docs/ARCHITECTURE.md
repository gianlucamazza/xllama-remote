# Architecture

`xllama-remote` is a Python package with a console script `xlr`. Inference stays on the backend (the xllama console, or any OpenAI-compatible server); this process is an HTTP client **and** a client-side agent harness. xllama proposes tool calls but never executes them (xllama ADR 0004/0005); `xlr` executes them on the PC, only after its permission engine allows them.

## Layers

```mermaid
flowchart TB
  CLI["cli/ (typer): commands, wiring"] --> UI["ui/: repl, doctor, render, output"]
  CLI --> Turn["turn: one way to build a request"]
  UI --> Turn
  Turn --> Agent["agent: tool loop + guards"]
  CLI --> Sessions["sessions: JSONL store"]
  CLI --> Trust["trust: folders tools may act in"]
  Agent --> Tools["tools/ + web/: registry, builtins, web_search / web_fetch"]
  Agent --> MCP["mcp: tools from MCP servers"]
  Agent --> Perm["permissions: deny > path > protected > ask/allow"]
  Perm --> Sandbox["sandbox: bubblewrap for run_shell"]
  Agent --> Hooks["hooks: pre_tool / post_tool"]
  Agent --> Context["context: token budget + compaction"]
  Agent --> Client["client: typed HTTP, busy retry, stream integrity"]
  Client --> LAN["backend: xllama LAN API or OpenAI-compatible"]
```

Code is split by layer under `src/xllama_remote/`; lower layers never import upper ones: `api` ← `harness` ← {`ui`, `daemon`} ← `cli`, with `ui` and `daemon` unaware of each other. `tests/test_layers.py` checks every import, lazy ones included ([ADR 0002](adr/0002-scalable-structure.md)); a new package has to be given its layer there.

| Package / module | Role |
| --- | --- |
| `api/config` | Resolve base URL, profile, backend, API key and language; `[agent]`, `[trust]` and `[[hooks]]` tables |
| `api/backend` | What the server can do: `/health` capabilities on xllama, a per-backend table otherwise |
| `api/catalog` | xllama catalogue: `n_ctx`, display name, kind, role and tool capability per model id, for servers that report less; `facts`/`is_chat` prefer what `/v1/models` reports (#572) and keep embedding and image models out of the chat pick |
| `api/discovery` | `xlr discover`: TCP connect + `/health` over a private range (this network via the Linux netmask when it has ≤1024 addresses, else the /24 around this machine), xllama replies only |
| `api/errors` | Typed errors, each with a stable exit code |
| `api/sse` | `data:` frames with `[DONE]` tracking; NDJSON for `/api/pull` |
| `api/sampling` | `Sampling` (temperature, top_p, top_k, repetition_penalty) and which fields a server takes: the OpenAI ones everywhere, more only where xllama's `/health` `sampling` lists them; the client negotiates once, lazily |
| `api/wire` | The chat wire format, no I/O: `Completion`, `ToolCall`, `StreamEvent`, `ModelInfo` and their parsers (replies, tool calls, usage, reasoning fields) |
| `api/network` | Whether a host is on this machine or the LAN (no DNS), so its requests skip the environment's proxy but keep its CA settings (#70) |
| `api/client` | Transport and every LAN API endpoint; 503 retry; truncation detection; stream assembly |
| `harness/turn` | Builds every request (profile, tools, system prompt, environment) for the REPL, `xlr run` and the evals |
| `harness/models` | `ModelProfile`: per-field resolution (override → backend → models.dev → catalogue → default); reply and request budgets |
| `harness/environment` | The `<environment_context>` block, built once per turn and stored with it |
| `harness/language` | The configured reply language and its system-prompt line |
| `harness/reasoning` | Inline `<think>` blocks from thinking models |
| `harness/context` | Token estimate (chars/3) and the compaction ladder |
| `harness/compaction` | `/compact`: the model summarizes older turns into one message |
| `harness/sessions` | JSONL conversations under the platform data dir, with append-only turns and atomic rewrites |
| `harness/permissions` | Decides each tool call; enforced in code, never in the prompt |
| `harness/tools/` | `read_file`, `list_dir`, `grep`, `write_file`, `edit_file`, `run_shell`, `get_current_time`; profiles |
| `harness/tool_retrieval` | Trims a tool set larger than `max_tools` per turn (BM25) |
| `harness/bm25` | The BM25 scorer shared by tool retrieval and web passages |
| `harness/trust` | Workspace trust: which folders tools may act in |
| `harness/sandbox` | bubblewrap confinement for `run_shell` (Linux): system dirs read-only, no sockets, no network, writes only in cwd |
| `harness/hooks` | User shell commands around tool calls, run in the agent's working folder; exit 2 blocks |
| `harness/web/` | `web_search` (SearXNG / Brave providers) and `web_fetch`: pinned public-only GET, trafilatura extraction, BM25 passages, URL provenance |
| `harness/mcp` | MCP client (official SDK, optional extra): servers from `[mcp.servers.*]`, tools in the same registry |
| `harness/agent` | Model turn → validate → permit → hooks → run → `tool` message → repeat |
| `harness/runtime` | `SessionRuntime`: one conversation without a terminal (state, model switch, `/clear`, `/compact`, agent and chat turns, saving, approvals through a callback). The REPL and `xlr run` drive it; the local daemon holds one per open session |
| `harness/evals/` | `xlr model eval`: `cases` (schema, loader, `cases/<suite>/<category>.jsonl`), `checks` (the check registry), `runner` (one executor per case mode, variants), `report` (results, summary, save, compare) |
| `ui/commands` | Shares slash command recognition, aliases and help with dispatch and completion |
| `ui/command_panel` | Owns the temporary, scrollable command output above the fullscreen editor |
| `ui/repl` | Interprets slash commands and presents runtime events for the fullscreen, line-editor and plain modes |
| `ui/fullscreen_session`, `ui/fullscreen` | Connect one turn worker to the terminal application, its editor and modal dialogs |
| `ui/fullscreen_render`, `ui/transcript` | Convert deltas and completed messages to a scrollable transcript that reflows at the terminal width |
| `ui/doctor` | Config → TCP → `/health` → `/v1/models` → one-token chat |
| `ui/render` | Streamed replies and agent events for humans and scripts (`-o`) |
| `ui/output` | stdout for data, stderr for diagnostics, `--json`, `NO_COLOR` |
| `daemon/` | `xlr daemon` (optional `[daemon]` extra, [ADR 0001](adr/0001-local-daemon.md)): Starlette app on loopback (or a private LAN address with `--allow-lan`) behind a Host/Origin allowlist and a bearer token (`0600` file), single instance by a lock held for its lifetime, state file for other processes; `service` runs sessions and turns (see [Local daemon](#local-daemon)), `turn_end` writes and reads back the `done` event that ends a turn |
| `harness/cancel` | Cooperative cancel of a turn on another thread: checked between steps, before each tool call and on every streamed line |
| `cli/state` | What every command shares: `State` (config, client, model profiles), the common options, `fail` |
| `cli/agent` | The agent a command runs: approvals, sandbox, permissions, hooks, MCP hub, web settings, `make_agent` |
| `cli/trust` | `ensure_trust`: tools in a folder only if trusted, asked once, or refused |
| `cli/` (commands) | Thin typer layer: argument parsing and wiring only |

`scripts/console/` holds the hardware-in-the-loop measurements (card sampling vs server defaults, tool calls before and after a server build) with the rules for the shared console; their receipts live in xllama `bench/results/`. Tests mirror the layers: `tests/api`, `tests/harness`, `tests/ui`, `tests/daemon`, `tests/cli`, plus `tests/e2e` (real `xlr` processes and daemon against the fake xllama in `tests/fakes`), `tests/live` against a console and `tests/test_layers.py` for the import rule.

## Wire contract (xllama `docs/api-endpoint.md`)

- Base `http://<host>:<port>/v1`, default port 11434, plain HTTP, no auth. `/health` and `/api/*` live at the origin (no `/v1`).
- Bodies are bytes with `Content-Length`; the server answers `411` to `Transfer-Encoding`.
- Single slot: a second request gets `503 {"error":{"message":"busy"}}`. The client retries with jittered backoff (0.25 s doubling to 4 s, budget `--wait`, default 30 s) **only before a reply starts**; a started stream is never replayed.
- Streams: `chat.completion.chunk` events, a final chunk with `finish_reason` and `usage`, then `data: [DONE]`. No `[DONE]` → `StreamTruncatedError` (exit 5) with the partial text kept. A mid-stream `{"error":…}` event raises.
- The parser is chosen by Content-Type: 1.7.0.0 answers a streamed tool proposal with one JSON completion; 1.8.0.0 with SSE after parsing, including indexed `delta.tool_calls[]`.
- Errors: OpenAI routes `{"error":{"message","type","code"?,"param"?}}`, Ollama routes `{"error":"…"}`. `404 is not on this console` → missing model; any other 404 → wrong base URL or older server. `context_length_exceeded` → `ContextLengthError(param)`.
- Capabilities come from `/health` `capabilities` and `/v1/models` metadata (`n_ctx`) when the server reports them (xllama #572), otherwise from the per-backend table and the catalogue. There is no version field yet.

## Interactive terminal

The CLI chooses the presentation once at startup. An interactive terminal opens one full-screen `prompt_toolkit.Application`. `--no-alt-screen` chooses the line editor and `--plain-repl`, redirected streams or `TERM=dumb` choose basic line input. All three use the same REPL command dispatch and runtime. The line editor and fullscreen composer share slash completions, Tab and Alt+Enter bindings.

```mermaid
flowchart LR
    Editor["Composer and modal dialogs"] -->|submit| Worker["Single turn worker"]
    Worker --> Repl["REPL commands and turn callbacks"]
    Repl --> Runtime["Local or daemon runtime"]
    Runtime -->|events and result| Repl
    Repl -->|preview, commit, diagnostics| Transcript["Transcript"]
    Repl -->|command output| Panel["Command result panel"]
    Panel -->|redraw| Editor
    Transcript -->|redraw| Editor
    Repl -->|approval or model selection| Editor
```

**During a turn.** The UI thread handles keys, scroll, resize and the elapsed-time indicator. The worker owns the request, profile lookups, command dispatch and session mutations. A second Enter during generation leaves the draft in the editor. Ctrl+C signals the active turn's cancellation token. Streaming requests observe it at cooperative cancellation points. A synchronous tool or backend call can take until its next check to return. Slash commands run serially. In particular, `/compact` runs to completion once started, so the status line shows the command name and elapsed time.

**Reading and composition.** The header prioritizes the selected model and tool profile. The fullscreen editor routes slash command output, including errors, to a short-lived panel. The panel has its own scroll position. Esc or another submission dismisses it and preserves the conversation. A command that changes state (model, tools, language, thinking, history) also records the change and its notes in the transcript through `record()`, which bypasses the panel, and asks the session to refresh the header on the worker. Warnings have their own role. The transcript identifies the speaker and separates tool output and diagnostics from answers. A streaming answer has one provisional region. Completion replaces it with the Markdown answer. The transcript caches parsed documents and rebuilds wrapped rows when the terminal width changes. While it follows the newest output it lays out only the last rows (`LAYOUT_AHEAD`, 200) after a resize, a clear or a resume, and older entries when a scroll, Home or a search reaches them; a reader scrolled back gets the whole layout, so their position keeps its meaning. The streaming preview lays out each finished line once. `scripts/bench_transcript.py` measures it: with 200 exchanges a resize went from 601 ms to 29 ms and a resume from 1.0 s to 0.14 s; a 20 000-token stream from 26 ms to 0.2 ms per frame (median); the first search step pays the whole layout once (about 1 s at 200 exchanges). Code blocks preserve indentation, and a narrow layout can fall back to the source to keep table contents readable. An interrupted stream keeps its available text under a partial-reply label. The viewport follows new output until the reader scrolls back. Ctrl+F searches the rows laid out at the current width (a resize drops the mark until the next step) and marks the matching row. The idle status line shows context and cache values the session computes on the worker after each turn or change, never on a paint. `/copy` writes an OSC 52 sequence through the application's output on the UI thread. Draft history is a prompt_toolkit file history in the user state folder, cut to its last 1000 entries at start, and only for a saved chat. The composer remains available at the bottom. Opening a saved session reconstructs visible exchanges using the same filtering rules as `/history`, with the tool calls and results between them (`display_timeline`). Code blocks carry the only colour taken from Rich: Pygments highlighting in the ANSI palette, marked by a style meta key. A successful `/clear` clears both the runtime history and the fullscreen transcript.

**Switching sessions.** `/sessions` and `/new` end the REPL with a `Relaunch` (a session id, or a new session with the current model, tools and folder). `launch_repl` loops: it closes the runtime, client and MCP servers of the chat it leaves and opens the next one the same way `xlr sessions resume` would, in this process or through the daemon. Rebuilding everything keeps one code path for both runtimes instead of swapping a runtime in place. Deleting from the picker uses the same path as `xlr sessions rm`.

**Dialogs and shutdown.** Model selection and tool approval temporarily take keyboard focus in the existing application. A model detail probe runs on the worker so navigation and dismissal remain available. An approval identifies the requested action and its target. Enter declines and Alt+Y confirms. Closing a dialog restores the draft. One dialog is open at a time: a second request waits for the first to close. Esc resolves within 0.15 s: the input parser holds a lone Esc byte 0.05 s (`ttimeoutlen`) and the key bindings wait 0.15 s for an Alt key (`timeoutlen`). Ctrl+O replaces the layout with a viewer of the whole tool outputs the chat keeps (the last 50); a worker's dialog may replace the viewer, and closing the viewer never closes that dialog. Exiting the application releases pending dialog waiters, signals cancellation and joins the worker before the CLI releases the client and session. The terminal application restores the original screen and input modes.

**Errors.** While the application runs, log records go to a rotating file in the user log folder (`ui/logfile.py`), never to the terminal it draws on. A failed turn and an exception on the UI thread (a key handler, a paint) are logged with their traceback and named in the transcript with the file's path; the application replaces prompt_toolkit's handler, which printed over the screen and waited for Enter, and keeps running. The end-to-end tests start `xlr` on a pseudo-terminal and check both restoration sequences and terminal attributes after `/exit` and SIGTERM.

## Session storage and preferences

The CLI resolves the requested session ID once and passes the same snapshot to the local launcher or daemon client. For a continuation, explicit launch options take precedence over saved fields. A missing field falls back to the normal startup value. New interactive sessions read the tool profile from `[agent] interactive_tools`, and new one-shot runs use `read`. The resolved workspace goes through the trust check on each launch.

`harness/sessions.py` owns the JSONL format. The header records the workspace, tool profile, model and conversation preferences. An absent language field inherits the configured language. The stored value `auto` denotes an explicit choice to mirror the user. `SessionRuntime` restores language and reasoning visibility and commits changes before updating its in-memory state. The daemon exposes the same settings over its session API. Changing workspace or tools can reopen the daemon runtime from disk. The terminal's temporary edit and folder grants expire when the attachment ends.

A complete turn is appended as a single record. Settings changes, clear and compaction use atomic replacement and check the file revision under the store lock. Read-only continuations restore the snapshot into memory. `sessions rm` asks the running daemon to delete the session so its controller and active-turn checks apply.

User defaults and trusted folders live in the platform configuration directory. Updates to `config.toml` take a lock across the read and edit, then publish the complete file by atomic replacement. Session commands update the conversation header. `xlr config tools PROFILE` updates the default for future conversations.

## Agent loop

`harness/turn.py` builds every turn the same way for the REPL, `xlr run` and `xlr model eval`:

1. Resolve the `ModelProfile` (`harness/models.py`): per field, override → backend probe → models.dev → xllama catalogue → default. Sampling (`temperature`, `top_p`, `top_k`, `repetition_penalty`) is part of it, and `profile.sampling` is what a request carries, filtered to the fields the server accepts (`api/sampling.py`). Where the server applies each model's own values (xllama `/health` `capabilities.model_sampling`, v1.11), the backend layer reads them from `/v1/models` `sampling` for display, and a request carries only `[models."<id>"]` overrides; the catalogue's sampling serves older consoles only.
2. Offer the chosen tool profile plus tools from enabled MCP servers (`harness/mcp.py`) with `tool_choice: auto`; BM25 retrieval (`harness/tool_retrieval.py`) trims only sets larger than `max_tools`. It keeps `list_dir` and `read_file`, indexes each tool by name, description, parameters and `Tool.doc` (for built-ins, everyday words in it/es/fr/de/pt from `harness/tools/keywords.py`, never sent to the model), and breaks ties in profile order. The query is the previous user request plus the current one (`harness/turn.py:retrieval_query`), the conversational-search baseline, so a follow-up such as "riprova" retrieves what the request before it needed. Matching is lexical, so `retrieval` eval cases measure its recall (`retrieval_recall`).
3. System prompt = one base prompt (or a `[models."<id>"] system_prompt` override that won an eval) + the configured reply language. The plain-chat prompt (`-t none`) says that no tools are available, so the model does not claim to read files or invent their output. The system message is rebuilt every run and never stored in the session; one left mid-history by an older version is dropped before the request is built. Each turn adds an `<environment_context>` user message just before its own message, and it is stored with the turn (as Codex stores its context items); see "Prompt reuse" below.
4. For each proposed call: validate → permissions → `pre_tool` hooks → run → truncate → `post_tool` hooks → `tool` message.
5. Guards: `--max-steps`, identical consecutive calls (doom loop), malformed-call budget, `context_length_exceeded` recovery.
6. How the task ends is the turn protocol (`Agent.protocol`, [ADR 0003](adr/0003-agent-turn-protocol-and-context-budget.md)). Under `auto` a reply without a call is the answer. Under `required` (every step) and `after-call` (once the model has proposed a call other than a control call, even one denied or unknown) the request sends `tool_choice: "required"` and offers the control tools `finish(answer)` and `ask_user(question)` (`harness/tools/control.py`) beside the profile, outside retrieval and never dropped by the context recovery. One well-formed control call ends the run (`done` or `asked`), and its text is stored as a plain assistant message, never as the call, so history, `-t none`, `/history` and older versions read it unchanged. A control call beside others, or with a missing or empty argument, is a malformed call (the `MAX_REPAIRS` budget, outside the doom-loop count); it is sent back within the run and removed with its error from what is saved (`without_controls`). Where the profile does not enforce `required`, an eval protocol variant fails each case instead of running as `auto`. Text where a call was required ends the run as `invalid_reply`, shown as a warning and never as the answer. The protocol runs only where the profile says the server enforces `required` (`tool_choice_required`: xllama per model from `/v1/models` capabilities, off for Ollama and for xllama without per-model capabilities, on for other OpenAI-compatible servers). `xlr model eval --variant protocol-*` measures it.

### Model selection

`harness/model_choice.py` holds the rules, with no I/O: `validate(id, listed, backend)` accepts only a chat model the backend lists (case fixed, embedding/image models refused, catalogue-only xllama models pointed to `xlr model pull`, close ids suggested; only xllama's list is authoritative, so elsewhere an unlisted id is tried with a warning; an empty list cannot be checked and the id is used as given), `default_model` picks the active chat model else the first, `choices` builds the picker rows. `State.pick_model` applies them at startup (`-m` and the config's model must be valid; a resumed session's missing model falls back with a note); `Repl.switch_model` is the only way the REPL changes model and moves every dependent field with it (`apply_profile`: n_ctx, max_tools, reply budget, reasoning, temperature; the context figure; the session header). `ui/picker.py` is the searchable list behind both `sessions resume --pick` and bare `/model`.

### Prompt reuse

llama.cpp and xllama keep the KV cache of the previous request and evaluate only where the new prompt differs; hybrid models (LFM2) can only go back to a saved checkpoint, so a difference early in the prompt costs everything after it. The harness keeps requests append-only:

- tools → system → history → new turn, in that order; the system message is the same bytes every turn (only `/lang` changes it), and the environment block is part of the history, built once per task;
- when retrieval trims a profile, the chosen tools keep profile order, so the same set gives the same bytes. A different set still changes the prompt near its start: per-turn retrieval trades prompt reuse for fewer tools, and runs only when the profile exceeds `max_tools` (the default `read`, with or without the web tools, never does);
- `[agent]`-level changes (`/tools`, `/model`, `fit()` dropping old turns, `/compact`) rewrite the prefix by design.

**Prompt warm-up.** A reused prefix helps only once the backend holds it. After a model load, or after another client used the console, the first turn would prefill the system message, the tool schemas and the history itself. On xllama, the interactive REPL sends that opening ahead, while the user types: at start and after `/model`, `/tools` and `/lang`, the commands that change it (`SessionRuntime.warm`, through the daemon's `POST /v1/sessions/{id}/warm`).
- **Same bytes:** `Agent.warm` and `Agent.run` build the opening the same way (`Agent._opening`, the offered tools and `tool_choice` of the first step); plain chat sends the chat turn without its message.
- **One request:** it asks for one token, not streamed, and is sent once. A busy console is skipped, never retried.
- **Never in the way:** the conversation's next console request waits for it, and in the daemon its own turn is not refused for it (`Busy` is for other sessions). It records no usage, so the prompt budget's calibration is untouched.
- **Where it does not run:** never for `xlr run`, evals or another backend.

Measured on Series S, qwen3-4b, `-t all` (2026-11-29): with another model resident and 30 s of typing, the first turn took 32.1 s without the warm-up (918 prompt tokens, none cached) and 2.0–4.0 s with it (857–905 cached).
- **When retrieval picks other tools:** the warm-up has no message yet, so retrieval runs on the history alone, and a first message can make it pick a different set. Offered `get_current_time` instead of `run_shell`, the first turn took 8.7 s (629 of 901 tokens cached): everything before the first differing schema is still reused.

The client reads the backend's `usage.prompt_tokens_details.cached_tokens` (and `completion_tokens_details.reasoning_tokens`) into flat `usage` keys, and `xlr model eval` sums them as `prompt_tokens_cached`, so the reuse is visible on any backend that reports it.

Measured on the local LFM2.5-1.2B (llama.cpp `timings.prompt_n`, 8 turns, `read` + web tools, 2026-11-26): the first request of each later turn evaluated 592–912 tokens when the block was re-inserted before the latest message, about 113 with it stored; 6148 → 1835 tokens over the conversation.

What the harness does **not** do: guess the user's language, route tools by keywords, or retry replies that claim an action. Those are measured by the eval (`text_instead_of_call`, `language_match`) and, where they are server defects, filed upstream (xllama #563–#566).

## Measuring

`xlr model eval` (`harness/evals/`) runs the suite through the same `harness/turn` path users run; agent cases stop after the first call, chat cases go through the same `fit_chat` as the REPL. The `task` suite (`cases/task/`, `--suite task`) runs each case to the end instead, in a fresh copy of its fixture (`harness/evals/fixtures/`, data that ruff, mypy and pytest skip) with `yolo` permissions and `sandbox = "bwrap"`: file tools stay in the copy, and `run_shell` runs only in bubblewrap (without it the case fails with the reason, nothing runs unconfined). Tools are offered through the same BM25 retrieval as `-t all` (`max_tools`), so `offered` in a row shows whether a needed tool was left out; replies get `xlr run`'s 512-token budget. Afterwards the harness runs the case's `verify` commands, which are its own (argv lists, never a file in the copy) but execute code the model wrote, so they run in the same sandbox (`{python}` = its `python3`; no network, reduced environment, empty home). It diffs the copy against `allowed_changes`: files by content hash, symlinks by target (never followed), directories as entries, ignoring `__pycache__`. Inspect cases also need a `read_file`/`grep` on one of `read_any`, so a plausible guess does not pass. A task report's summary has the task checks and `median_steps`; a v1 summary keeps its keys. A seed lowers the variance but does not make a run repeatable (llama.cpp logits depend on batch shape, and a cached prefix is evaluated differently from a fresh one), so the unit is a set of trials, not one score:

- `--repeat N`: trial t sends `seed + t`; the summary has the mean per-case pass rate (pass^1) with a 95% percentile bootstrap interval over cases (not the normal approximation, which is too narrow below a few hundred items) and, for N > 1, the cases that passed every trial (pass^k, as in τ-bench).
- Scoring is a registry (`harness/evals/checks.py`, [ADR 0002](adr/0002-scalable-structure.md)): each `Check` says when it applies to a run's `Outcome` and scores it; a case passes when it ran without an error and no check that applies failed (`checks.passed`, the one definition the summary, `pass_rate` and `--compare` share). A check with a `metric` gets its own summary line. Reports saved before the registry, with one `*_ok` field per check, are still read.
- `missing_param` cases get a second step: `asked_after_error` says whether, after a tool error, the model asked the user or called again (the score is still the first call).
- `--compare`: paired on the cases both reports ran, one outcome per case, since trials of one case are correlated. Each case's pass rate (any number of trials) in both reports; the mean difference with a bootstrap interval over cases, `within_noise` when it contains zero; an exact sign test on the cases that got better vs worse, which is McNemar's exact test when each report has one trial (`harness/evals/stats.py`, no dependencies, fixed resampling seed).

## MCP client

`harness/mcp.py` uses the official Python SDK (`mcp`, optional extra), whose `Client` speaks stdio and Streamable HTTP. The SDK is async, so one event loop on a background thread owns every connection for the life of a run or REPL session (`McpHub`), and the sync agent loop calls into it with a timeout. At start it lists each server's tools, with pagination, and turns them into `Tool`s:

- names stay the server's own unless they clash or contain characters OpenAI-style APIs reject (then `server_tool`);
- the description is put on one line, every paragraph included, and cut at 300 chars; when it is cut, the full text is still indexed by retrieval (`Tool.doc`);
- `title` and `$schema` are stripped from input schemas.

A server that fails to start is reported and skipped. A stdio server gets the SDK's safe default environment plus only the variables named in `env`. Results keep their text parts (structured content when there is no text). An `isError` result becomes a tool error the model can see.

## Context ladder

1. Truncate tool outputs over 1500 chars.
2. Replace all but the newest 3 tool results with a stub.
3. Drop the oldest turn groups. An assistant message with `tool_calls` drops together with its tool results. The system message and the current turn are never dropped.

The server trims too; trimming here first keeps transcripts valid (no orphaned `tool` messages) and visible.

The ladder fits the history around the reply budget (`reply_budget`: the requested `max_tokens`, at least 512 for reasoning models). After fitting, `request_budget` sets the `max_tokens` actually sent, never more than the prompt leaves in `n_ctx` (minus a 32-token margin): a reasoning model gets up to `REASONING_REPLY_TOKENS` (1536, or a larger `max_tokens`), because its thinking and its answer share one budget, and "the rest of n_ctx" was ~6000 tokens and 7 minutes on the console at n_ctx 8192; other models keep the configured value. Inside an agent run the prompt is counted from the server's `prompt_tokens` for the previous request plus an estimate of what was added, when the request starts with exactly that one and the server reports `cached_tokens` (in OpenAI's usage a part of `prompt_tokens`, so the count is the whole prompt; Ollama with its cache reports only what it evaluated): `Agent._prompt_tokens`, the trace's `counted`. The estimate alone runs ~1.25x high, so it never refuses a request. When a count grounded in the server's leaves less than the server's reserve (`reply_reserve`), `ContextBudgetError`, a `ContextLengthError` raised before sending (`param="tools"` when dropping the schemas could make room), goes through the same recovery as the server's: fewer tools, then compaction. Otherwise it says how much is missing. A reply cut at `max_tokens` ends the run as `truncated` (exit 1), not `done`, and calls in it, which may be partial, never run. With no text, it says the budget went into reasoning.

On xllama (`/health` `capabilities.tools_stream`), `XllamaClient.complete` sends `stream: true` and merges the events: a JSON reply sends nothing until it ends, so past `timeout_s` the client gave up while the console kept the slot to the end; a stream has keepalives every 5 s, and a client that leaves it aborts the decode.

The ladder loses whatever it drops. `/compact` in the REPL (`harness/compaction.py`, the Claude Code / Codex pattern) keeps it instead. It renders everything before the latest exchange, tool calls and results included, as one text transcript, cut from the oldest side to fit `n_ctx`. It sends that on the plain path and puts the reply at the start of the latest user message as `Summary of the earlier conversation: …`, rather than as a message of its own. If nothing of the transcript fits the context, it refuses instead. The system message and the latest exchange, from its user message on, stay as they are; that exchange's environment block is dropped with the older turns (transcripts leave blocks out, and the next turn brings a fresh one). When the history first stops fitting, the REPL says so once. `/compact trim` runs the ladder at half the context instead, with no request.

## Permission model

Order for built-in tools: `deny` patterns (any mode) → path must resolve inside `--cwd` (symlinks resolved) → xlr's own config and data directories never read or written → protected paths (`.git`, `.ssh`, `.aws`, `.gnupg`, `.env*`, `.netrc`, `.xlr`, `.direnv`) never written; secret stores (`.ssh`, `.aws`, `.gnupg`, `.env*`, `.netrc`) never read → reads allowed → writes ask (or `--accept-edits`) → shell asks unless it matches `allow_shell` without shell metacharacters (or `--yolo`). Without an interactive terminal, anything that would ask is denied.

The permission engine decides whether a command runs; the sandbox (`harness/sandbox.py`, `[agent] sandbox = auto|bwrap|off`) limits what it reaches once it does. On Linux, `run_shell` runs under bubblewrap with a Flatpak-style allowlist. The system directories (`SYSTEM_DIRS`) are read-only binds, and `/bin`-style symlinks are recreated. `/tmp`, `/var/tmp`, `/run` and home are tmpfs, because a read-only bind does not stop `connect()` on a Unix socket and Docker's socket means root. cwd is bound read-write, `sandbox_read` paths read-only. Protected entries in cwd are read-only and secret stores masked; for a symlink, the mask goes on its target, because bwrap cannot mount onto a symlink. The process runs with `--unshare-all` (no network), `--die-with-parent`, `--new-session`, and `--clearenv` with a short allowlist. A cwd that is `/` or contains home is refused, and so is one past `WALK_LIMIT` entries: cwd is searched before every command, because a command can add entries there, while `sandbox_read` paths (read-only inside, checked against home and secret-store names at config load) are searched once per process. `auto` probes once per process and falls back with a notice; `bwrap` makes `run_shell` fail instead.

### MCP tools

MCP tools (risk `mcp`) skip the path rules, because their server decides what they touch. `deny` patterns match `server.tool`; a call runs without asking only when its server lists it in `allow` (or with `--yolo`), otherwise it asks, and without a terminal it is denied.

### Web tools

Web tools (risk `web`) are offered by `get_tools(profile, web=True)`, which adds them to the `WEB_JOINS` profiles (`read`, `edit`, `shell`) when `[web]` is configured and `in_profiles` is not false; `web` and `all` always list them, and `web_search` is dropped without a provider. They skip the path rules too. `web_search` asks unless `allow_search` (or `--yolo`). `web_fetch` runs without asking when the URL is in the session's `UrlLedger` (URLs from user messages and from `web_search`/`web_fetch` results; the model's own text, `/compact` summaries and other tool results, which echo the model's arguments, never count) and its host matches `allow_domains`; otherwise it asks, noting a URL the conversation never showed. `deny` matches `web_fetch:<host>` and `web_search:<query>`.

What a fetch can reach is enforced in `harness/web/fetch.py` in every mode: public addresses only, the connection pinned to the checked address (name in `Host` and SNI), redirects re-checked (address, `deny`, and `Permissions.check_redirect`: a hop to another host outside `allow_domains` asks), a 45 s total deadline, no brotli/zstd, text types, `max_bytes`, robots.txt for URLs the model found. The page becomes markdown (trafilatura), is split into ~400-character passages and ranked with the BM25 scorer shared with tool retrieval (`harness/bm25.py`), and the best ones go back in page order within `TOOL_OUTPUT_LIMIT`. There is deliberately no summarising model call: on LFM2.5-1.2B summaries invented details, and the console has one inference slot.

## Local daemon

`xlr daemon start` ([ADR 0001](adr/0001-local-daemon.md)) is the writer of the session store while it runs. It listens on loopback; `--allow-lan` (#45, `daemon/server.bind_address`) accepts a private address (a public, multicast or reserved one is refused) once the token exists, and `0.0.0.0`/`::` only with `[daemon] allowed_hosts`. The Host allowlist (`allowed_hosts`) is the bound address, those names, and loopback when it listens there. Every request carries `Authorization: Bearer <token>`; errors are `{"error": {"code", "message"}}`.

| Endpoint | |
| --- | --- |
| `GET /health` | service, version, bind |
| `GET /v1/models` | `{"models": [{"id", "display", "active", "on_backend"}]}`: the rows of the REPL's `/model` picker (`harness/model_choice.choices`), re-read from the backend each time: chat models only, the active one first, and on xllama catalogue chat models not downloaded yet (`on_backend: false`, not selectable). Empty when the backend lists nothing; a list that cannot be read is `502` `backend_error` with the reason, never an empty list. The CLI layer hands the service this list (`Service.model_choices`); the daemon never reveals the console's address |
| `GET /v1/sessions` · `POST /v1/sessions` | list (as `xlr sessions ls --json`) · create `{"model"?, "tools"?, "cwd"?}` (201). A tool profile needs an absolute, trusted `cwd`, stored in the session header |
| `GET /v1/sessions/{id}` · `DELETE …` | header, messages and the current turn · delete (409 while a turn runs) |
| `POST /v1/sessions/{id}/messages` | `{"content": "…"}` starts a turn (202 `{"turn": n}`); optional `max_steps` (1–50), `max_tokens` (≥ 1) and `temperature` (0–2) apply to that turn only, in sessions with tools (#69; 400 otherwise) |
| `GET /v1/sessions/{id}/events` | SSE of the current (or last) turn: `turn`, `text`, `reasoning`, the agent's `tool_call`/`tool_result`/`denied`/…, then `done`, `error` or `cancelled`. `done` carries `model`, the name the backend's reply gave (a dated id or an alias, for usage lines), and `session_model`, the session's model after the turn (what a client shows and switches from). Ids are `<epoch>.<turn>-<seq>`: the epoch is random per daemon start and turns count across the daemon, so an id never names two events. `Last-Event-ID` of the same turn replays what came after it; any other id replays the whole current turn. A comment line every 15 s while the turn is quiet. Readers wait on the server's loop, not on threads |
| `POST /v1/sessions/{id}/approvals/{approval}` | `{"allow": true\|false}` answers an `approval` event (204; 400 not a boolean; 404 unknown; 409 `approval_resolved`) |
| `PATCH /v1/sessions/{id}` | `{"model"?, "tools"?, "cwd"?, "mode"?, "language"?, "show_thinking"?}`: a model switch (the same rules as `/model`; the answer has `switch` with `ok`, `error`, `notes`, `warnings`), the tool profile, folder and mode (`default` or `accept-edits`; never `yolo`) written to the header and the session reopened with them, the reply language and reasoning visibility |
| `GET …/state` · `POST …/clear` · `POST …/compact {"trim"}` | what a client shows (model, tools, context, limits) · `/clear` · `/compact` (502 `not_compacted` when the summary fails) |
| `POST /v1/sessions/{id}/warm` | start the session's prompt warm-up in the background (202); skipped while another request holds the console |
| `POST /v1/sessions/{id}/cancel` · `…/close` | cooperative cancel (202; 409 `no_turn`) · forget the open session and stop its MCP servers; the file stays (204) |

- **One console request at a time** (#44). The console has one compute slot (xllama `docs/api-endpoint.md`, «Concurrency»), so every compute request (chat, embeddings, images) passes `daemon/gate.ConsoleGate` (the client's `compute_gate`). The gate is held per request, not per turn: a turn waiting on an approval or running a tool holds nothing, and another session's turn can run meanwhile. A running turn that needs the console while it is held waits in arrival order (a cancel stops the wait, and also a busy-retry wait for the console's own 503); only a new turn arriving while it is held gets `503` `busy` with `busy_session` and `Retry-After`. A second turn on the same session is `409` `turn_running`. The daemon talks to the console only while a turn runs.
- **One controller per session** (#44). Clients send `X-Xlr-Client` (1–64 of `[A-Za-z0-9_-]`, a random id per CLI process or browser tab; without it a client is `anonymous`). The client that posts a turn, or opens its event stream, becomes the session's controller. It keeps the session while it streams, while its turn runs, and for 30 s (`reconnect_grace_s`) after both end, so a phone that drops off Wi-Fi gets its session and its pending approval back, and nobody else can answer meanwhile. Another client gets `409` `controller_attached` on events, messages, approvals, cancel, close and delete; reads (`GET`) stay open. Explicitly closing an idle attachment releases its controller for the next CLI invocation. The same client may hold several streams (a reconnect overlapping a dying one). A refused post leaves no lease behind. Client ids are not credentials: the bearer token is.
- **A turn** runs on a worker thread through the session's `SessionRuntime`, built with the REPL's model and profile rules, the session's folder and tool profile, and its own MCP hub. Nothing of a failed or cancelled turn is saved. The slot is freed before the last event, so a client may post as soon as it reads `done`.
- **Opening** a session (model list, MCP servers) happens outside the service lock; a session deleted meanwhile is closed again, not left open. The folder's trust, and that it still resolves to itself, are checked when a session opens and before every turn (409 `untrusted_cwd`, `cwd_moved`). A session another process wrote is dropped after the failed turn (`session_changed`) and reopened from disk by the next message.
- **Errors** are JSON on every path: a bad config while opening is 500 `config_error`, an unreachable console 502 `backend_error`, an invalid id 404.
- **Stopping** (SIGTERM, Ctrl+C) refuses new turns, cancels running ones and ends every event stream at once, then gives connections 5 s.
- **Cancel** takes effect at the next line from the server: xllama sends an SSE keepalive every few seconds, also during a prefill, and closing the reply tells it the client left. A streamed tool proposal sends nothing until it is generated, so the console stays busy until then (xllama#594). Not interrupted: a busy retry's wait (at most `--wait`, 30 s) and the non-streamed fallback; both are checked when they return.
- **Approvals** (#42): when the permission engine would ask, the turn emits `approval` (`approval`, `tool`, `target`, `summary`, `timeout_s`) and waits. The client answers with `POST …/approvals/{approval}` (`{"allow", "reason"?}`: a deny may say why, e.g. no terminal to ask on; the model reads "declined by the user: <reason>", printable characters only, at most 200); the first answer wins and `approval_resolved` (`allow`, `reason`) follows. Without an answer it is a deny: after `[daemon] approval_timeout_s` (default 300; `expires_at` gives the wall-clock end, and later approvals of that turn are then denied at once), when no client has been reading the turn for 30 s (counted from when the last reader left; a reconnect in time is shown the question again, even past its `Last-Event-ID`), on cancel, or when the daemon stops. A cancel also wins over an allow that has not run yet, so a cancelled turn never acts. Only the session's controller can answer while it is attached. The fullscreen controller can reuse an explicit write grant when the executor supplies a matching `write_workspace`; `deny` rules, protected paths and the sandbox apply first, so a call they refuse is never asked. The daemon never asks on its own terminal, and never asks for workspace trust (the CLI collects local consent and the daemon checks it before tool execution).
- The state file lists the open sessions (for #43). Shutdown cancels running turns, waits for them and closes every hub.
- An open session nobody uses is closed after `[daemon] idle_close_s` (default 1800, 0 never; #68), so an abandoned phone tab does not keep its MCP servers running. Idle means no turn or operation running, no approval waiting and no controller: no event stream, and the reconnect grace over. Time counts from the last open, turn or operation, or from the end of the grace if that is later. The daemon checks every quarter of the limit and at least once a minute, so a session closes within the limit plus one interval. The file stays, and the next message opens it again.

Interactive folder grants are scoped to the resolved folder, session ID and CLI controller. The local CLI holds an exclusive SQLite transaction in xlr’s protected configuration directory. The daemon probes it read-only before using a temporary grant. Closing the CLI releases the transaction, including on process death. The editor keeps its write approval in memory and answers only requests marked by the permission engine as workspace writes. The daemon checks folder trust again after an approval wait.

## Web client

`daemon/static/` (`index.html`, `app.js`, `app.css`; no framework, no build) is served at `/` by the daemon (#46, #47). Those three files (and an empty `/favicon.ico`) are the only paths that skip the token (a browser cannot send a header on navigation); they keep the Host/Origin checks, and every response carries `Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; require-trusted-types-for 'script'`, `Cross-Origin-Resource-Policy` and `-Opener-Policy: same-origin`, `nosniff`, `no-referrer`, `no-store` and `X-Frame-Options: DENY`. The page asks for the token once (kept in `sessionStorage`), sends a random `X-Xlr-Client` per tab, lists and creates sessions, and runs turns with the same API as the CLI: events through `fetch()` and a `ReadableStream` (EventSource cannot send the header), resumed after a drop from the last event seen, each turn's stream aborted when the view leaves its session, text set with `textContent` only and bidi/invisible characters shown as escapes, approval cards answered with `POST …/approvals/{id}`, a "session in use" note on `409 controller_attached`. A settings panel in the chat view (#71) switches the model (a picker over `GET /v1/models`, matched to the session's model ignoring case and `:latest` as `/model` does, read again after a switch; a list the backend cannot give is said, not shown as empty; then `PATCH {"model"}`: a switch the daemon refuses keeps the old model and shows `switch.error`), sets the tool profile and folder (`PATCH {"tools", "cwd"}`: the daemon's `400` without a folder or `409 untrusted_cwd` is shown, the form keeps what was typed), and deletes the session after a confirmation inside the page, never a browser dialog (`DELETE`, back to the list; focus moves to Keep and back to Delete, and no message is sent while it is open). These controls are disabled while a turn runs, and no message is sent while a change of the open session is under way; a change of a session the view has left locks nothing and its late reply is dropped. Error messages from the daemon go through the same bidi/invisible escaping as replies. Reloading resumes the open session and a running turn (the `turn` event carries the user's message, so it shows before the turn is saved); an open question comes back, counted down from `timeout_s`; a session that cannot open falls back to the list, a refused token to the login, and a duplicated tab gets its own client id. `tests/daemon/web/run.js` checks this behaviour under node with a fake DOM. An empty reply with `finish_reason: length` is explained as running out while reasoning; the usage line shows the API's counts.

## Attaching to the daemon

With a daemon running (its lock held, `daemon/state.read`), the CLI attaches to it (#43): `xlr` (the REPL), `xlr sessions resume`, `xlr attach [ID]` and `xlr run` with a tool profile. `daemon/client.DaemonClient` reads the token file the state file names and sends a random `X-Xlr-Client` per process, so the CLI is one controller. `daemon/remote.RemoteRuntime` has the surface the REPL uses from `SessionRuntime` (`harness/runtime.Runtime`): turns are posted and their events become the same callbacks (deltas, agent events, the final answer), approvals are asked with the REPL's prompt and answered over the API, Ctrl+C cancels the turn on the daemon, and `/model`, `/tools`, `/lang`, `/clear`, `/compact` are `PATCH`/`POST` calls. The CLI still asks workspace trust itself and reads the model list from the console (never a compute request), then creates the session with this `--cwd`, tool profile and mode, or updates a resumed one. Ctrl+C cancels the turn there and waits until it has ended, so the next message is accepted; a reconnect that resends an approval already answered here is not asked twice. When the REPL or `xlr run` ends, the session is closed in the daemon (its MCP servers stop; the file stays), so `--no-daemon` can use it again. Not through the daemon: `--no-save` (it writes nothing), `--yolo` (over HTTP everything that needs asking is asked), a one-shot `xlr run` in a folder trusted only for that run, `xlr run -t none`, and `--no-daemon`. Each of these refuses a session the daemon has open (two writers). `xlr run` without `--save` uses a daemon session that is deleted afterwards. Its `--max-steps`, `--max-tokens` and `--temperature` go with the turn (`harness/agent.TurnLimits`, applied by `Agent.limit` as the constructor applies the session's: `reply_budget`, the temperature as a profile override) and are not saved with the session (#69). A daemon is never started by the CLI. `PATCH` writes a new folder, tool profile or mode without opening the session first, so it also repairs a session whose folder moved or lost trust; an unchanged header does not reopen the session, and the reply language survives a reopen.

## Exit codes

`0` ok · `1` API/runtime error or agent stopped early · `2` usage/config · `3` console unreachable · `4` busy after retries · `5` truncated stream.

## Out of scope

Inference, model conversion, MSIX packaging, the on-console UI, Ollama `/api/chat` (xllama does not implement it), exposing the console port publicly, and a baked-in console address.

What is done and what comes next: [`ROADMAP.md`](ROADMAP.md). Threat model: [`SECURITY.md`](../SECURITY.md).

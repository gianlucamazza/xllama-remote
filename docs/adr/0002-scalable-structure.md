# ADR 0002: explicit boundaries, an eval check registry, negotiated server capabilities

- **Status:** accepted; decisions 1–3 implemented (#56, #59), 4 already in place, 5 implemented after xllama #609 (see the amendments)
- **Date:** 2026-11-26
- **Issues:** #54 (this ADR); implementation in one PR per phase (boundaries, evals, capabilities and sampling)

## Context

The package layers are clean today: `api` → `harness` → `ui` → `cli`, and no module imports against that order. Nothing enforces it, though, and four places are starting to cost more each time something is added:

- **Mixed modules.** `cli/common.py` (511 lines) holds the CLI state, folder trust, the agent factory, the MCP hub and warnings. `api/client.py` (729 lines) holds the transport, the wire parsing (`parse_completion`, stream events) and every endpoint.
- **Evals.** `harness/evals/__init__.py` (617 lines) and one `cases_v1.jsonl` (160 cases, 9 categories). A new check touches four places: `Case`, `CaseResult`, `EvalReport.summary()` and the metric tuple hard-coded in `cli/model.py`. The `abstention` check and the `empty_replies` metric each needed all four.
- **Server capabilities.** ~~They are a static table per backend kind, and xlr does not read `/health`.~~ Wrong when written: `api/backend.from_health` and `State.capabilities` already read `/health` `capabilities` (xllama #572), with the per-kind table as the fallback. See the amendment.
- **Sampling parameters.** They are a fixed set in `XllamaClient.chat_body`, and `temperature` travels alone from `ModelProfile` through `ConversationState`, `Agent`, the runtime and the evals. Sending `top_k` or a repetition penalty (xllama #609) would change five signatures, and the parameter names differ by server (`repeat_penalty` in llama.cpp, no `top_k` in the OpenAI API).

## Options

- **A. Keep growing the current modules.** Each step stays cheap, but the cost per change keeps rising and the layering can break unnoticed.
- **B. Rewrite around a plugin system** (entry points for backends, checks and tools). This is more than one maintainer and one console need, and it adds indirection.
- **C. Make the existing boundaries explicit and give each growing concern one home.** *Chosen.*

## Decision

1. **Layering is tested.** `tests/test_layers.py` parses imports with `ast`. It fails if `api` imports `harness`, `ui` or `cli`, if `harness` imports `ui` or `cli`, or if `ui` imports `cli`. No new dependency.
2. **One responsibility per CLI and API module.**
   - `cli/common.py` splits into `cli/state.py` (`State`, profiles, models), `cli/trust.py` (`ensure_trust`) and `cli/agent.py` (`make_agent`, `mcp_hub`, warnings).
   - Wire types and parsing move from `api/client.py` to `api/wire.py`.
   - Imports are updated, with no re-export shims: the repository is private.
3. **The eval suite is a package with a check registry.**
   - `evals/cases.py` holds the schema and the loader. Cases live in `cases/v1/<category>.jsonl`, loaded in a fixed order, with ids unchanged.
   - `evals/checks.py`: a `Check` has a name, a rule for which cases it applies to, and a scoring function over the run's outcome. `CaseResult.checks` maps check names to `bool | None`, and a case passes when no check is `False`.
   - `evals/runner.py` has one executor per mode (agent, chat).
   - `evals/report.py` builds the summary from the registry plus the diagnostic metrics (`empty_replies`, `prompt_tokens_cached`, …). `compare` still reads reports saved before the change.
   - The CLI prints the metrics the report declares.
   - A new check is then one entry in the registry, plus its cases.
4. **Server capabilities are negotiated.**
   - `api/capabilities.py` reads `/health` `capabilities` and `api`, and falls back to the static table for servers that do not report them.
   - Features are asked of the capabilities object, not of the backend kind.
5. **One `Sampling` value.**
   - `Sampling` holds `temperature`, `top_p`, `top_k`, `repetition_penalty` and `seed`.
   - It is a field of `ModelProfile`, resolved through the same layers as today's fields (override → backend → models.dev → catalogue), with its sources recorded.
   - `chat_body` writes it in the server's dialect and sends only the parameters the server accepts. `xlr model show` lists the rest as ignored by the server.
   - Model-card values enter the catalogue only after `xlr model eval --compare` shows no regression.

## Consequences

- Phases 2 (boundaries) and 3 (evals) change no behaviour. They are verified by an unchanged test suite, an identical `summary()` on a mocked suite before and after, and a `compare` against a report saved before the change.
- Phase 4 changes requests. It is verified per backend dialect, with `/health` mocked with and without `capabilities`, and by real evals within noise.
- xllama: #609 should also make `/health` report the sampling parameters it accepts, so the client does not have to assume them. Work in that repository follows its own rules: a separate worktree from `origin/main`, no client name in its issues or docs, and console use coordinated with its maintainers.
- What stays out: plugin entry points, dynamic loading, and a second transport. None is needed for the next steps in the [roadmap](../ROADMAP.md).

## Amendment, 2026-11-26

Checked against the code while implementing phase 4:

- **Decision 4 was already in place.** `api/backend.from_health` maps the `/health` `capabilities` (xllama #572) onto xlr's names, and `cli/state.State.capabilities` uses them, falling back to `CAPABILITIES` only for servers that do not report them. Commands ask `State.require(client, capability, …)`, not the backend kind. Nothing to build; the Context bullet above was wrong.
- **Decision 5 is deferred.** No server would read the new parameters today. xllama drops unknown fields silently (`docs/api-endpoint.md`: "Most other fields are ignored") until #609 lands. The strict OpenAI API rejects `top_k`, and llama.cpp and vLLM spell the repetition penalty differently. The model-card values in question are for the xllama catalogue. Building a dialect layer now would mean designing against a contract that does not exist yet. It resumes when #609 makes `/health` report the sampling parameters it accepts: `Sampling` is then designed against that contract, with the model-card values measured by `xlr model eval --compare` before they enter `api/catalog.py`. Until then, `temperature` stays the one sampling field in `ModelProfile`.

## Amendment, 2026-11-27: decision 5 implemented

xllama #609 shipped (xllama #616, in v1.10.0): `/health` lists the sampling fields a chat request may set. Decision 5 is built on that contract:

- `api/sampling.py`: `Sampling` holds `temperature`, `top_p`, `top_k` and `repetition_penalty`. `STANDARD` is the OpenAI chat fields, and `accepted_from_health` reads the list.
- The client negotiates lazily. With `negotiate_sampling` (backend `xllama` or `auto`), the first chat request reads `/health` once; the body is shared with `State`, so a command does not fetch it twice. `chat_body` sends only the accepted fields. Any other backend, or an xllama without the list, gets `STANDARD`, and its `/health` is never asked.
- `ModelProfile` gains `top_p`, `top_k` and `repetition_penalty`, resolved and checked like the other fields. `profile.sampling` replaces `temperature` in `Agent`, `ConversationState`, the evals, compaction and `xlr run`. `xlr model show` marks a value the backend would ignore.
- One difference from the decision text: `seed` stays a per-request option. The evals vary it per trial, and no model card sets it.
- Model-card values for the catalogue (`api/catalog.py`) still enter only after `xlr model eval --compare` shows no regression; this change adds none.

## Amendment, 2026-11-27: where per-model values live

Decided with the xllama maintainers. It replaces the line above about model-card values entering `api/catalog.py`, and the 2026-11-26 sentence that called them "for the xllama catalogue".

- **The server owns per-model defaults.** Sampling values from a model card go in the xllama manifest (`uwp/models/manifest.json`, milestone v1.11.0). There they serve every client (GUI, Open WebUI, scripts, xlr) from one source. On xllama a request field that is left out takes the model's value, then the server's global default (`sampling.h`: top_p 0.9, top_k 40, repetition_penalty 1.1). The xllama precedence is request > user setting > model > global.
- **xlr sends only what the user chose.** Once `/v1/models` reports each model's effective `sampling` with sources (xllama v1.11 PR 2), the `ModelProfile` backend layer reads it from there, for display and checks. Requests then carry only explicit `[models."<id>"]` overrides. The per-model values in `api/catalog.py` (temperature 0.1 on every LFM model) are removed then, not before: removing them earlier would drop LFM requests to the server's global temperature 0.8.
- **Download suggestions come from the server.** When `/health` lists `catalog` (xllama v1.11 PR 4), xlr reads `GET /api/catalog`, and the hand-written copy of the manifest in `api/catalog.py` is retired. A server without the route gets no suggestions, and xlr says why.
- **Unchanged:** sampling negotiation (decision 5, the `/health` `sampling` list) and xlr's context trimming. Trimming is the client's policy for its own transcript; the server's prompt fit is a safety net, not a replacement.

Implementation note (2026-11-27): the server-wide signal is `/health` `capabilities.model_sampling` (xllama #622); `/v1/models` gives every chat entry its effective `sampling` with a `source` per field (`model` or `default`). With the capability, `ModelProfile.server_sampling` is set and `profile.sampling` keeps only override-sourced fields. A console without it (v1.10 and earlier) keeps the previous behaviour, so the per-model values in `api/catalog.py` are not deleted but kept as that fallback, in the role the catalogue already has for servers before #572.


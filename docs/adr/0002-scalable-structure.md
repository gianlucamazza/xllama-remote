# ADR 0002: explicit boundaries, an eval check registry, negotiated server capabilities

- **Status:** accepted
- **Date:** 2026-11-26
- **Issues:** #54 (this ADR); implementation in one PR per phase (boundaries, evals, capabilities and sampling)

## Context

The package layers are clean today: `api` → `harness` → `ui` → `cli`, and no module imports against that order. Nothing enforces it, though, and four places are starting to cost more each time something is added:

- **Mixed modules.** `cli/common.py` (511 lines) holds the CLI state, folder trust, the agent factory, the MCP hub and warnings. `api/client.py` (729 lines) holds the transport, the wire parsing (`parse_completion`, stream events) and every endpoint.
- **Evals.** `harness/evals/__init__.py` (617 lines) and one `cases_v1.jsonl` (160 cases, 9 categories). A new check touches four places: `Case`, `CaseResult`, `EvalReport.summary()` and the metric tuple hard-coded in `cli/model.py`. The `abstention` check and the `empty_replies` metric each needed all four.
- **Server capabilities.** They are a static table per backend kind (`api/backend.py`, `CAPABILITIES`). Since xllama #572, `/health` reports the build's own capabilities, and xlr does not read them.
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

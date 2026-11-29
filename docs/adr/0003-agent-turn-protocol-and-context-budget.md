# ADR 0003: the agent turn protocol and the context budget

- **Status:** accepted. Points 9–10 (budget and outcomes) implemented in #83; points 1–8 (the turn protocol) in #87, behind eval variants, with `auto` as the default until the reasoning budget is measured (#90).
- **Date:** 2026-11-27; amended 2026-11-27 and 2026-11-29
- **Issues:** #79 (this ADR); measurement in #77 (per-request trace) and #78 (`--suite task`)

## Context

On the console, multi-step tasks fail even when single steps pass. `xlr model eval --suite task` (#78) runs fix/change/inspect tasks to the end on a fixture project and scores the outcome; the per-request trace (#77) says how each request ended. Baseline on xllama 1.10.0.2076, n_ctx 2048, 7 cases × 3 trials:

| Model | Passed | What went wrong |
| --- | --- | --- |
| lfm25-8b-a1b | 4/21 | 9 runs ended with a plan written as text (`{"analysis": …, "plan": …}`) or a tool call written as text, under `tool_choice: auto`; 4 requests came back empty with `finish_reason: length` |
| lfm25-1.2b-instruct | 1/21 | no empty request; wrong files, invented commands (`pytest`), refusals |
| qwen3-4b | 0/21 | 14 empty replies with `length`: xllama renders the tool path with thinking on while reporting `reasoning: false` (xllama #655), so xlr sent a fixed 512-token budget |

Three causes are in this client:

1. **Any reply without a tool call ends the task** (`harness/agent.py`, the `if not done.tool_calls` branch of `Agent.run`). Under `tool_choice: auto` the server's tool grammar is lazy: it applies only once the model emits the call marker. A model that writes its plan, or a call as text, therefore ends the task with that text as the "answer". This accounts for 9 of the 8B's 17 failures, 3 of them at the first step.
2. **The reply budget is computed from an estimate that is never checked against the server.**
   - `estimate_tokens` (`harness/context.py`) counts characters / 3, which errs on the safe side: two of the `length` stops ended at 1724 and 1791 tokens of 2048.
   - `reply_budget` (`harness/models.py`) raises a reasoning model's `max_tokens` to at least 512, and `request_budget` sends `max(max_tokens, n_ctx − estimate − 32)`.
   - So when the prompt leaves less than 512, the request asks for more than fits.
3. **A reply cut off at `length` ends the run as `done`.** A warning is emitted (`empty_reply_note`), and the REPL and the web client show it. But `stopped` is `"done"` with an empty answer, `xlr run` exits 0, and the daemon records the turn as answered.

The other causes belong to the server and are tracked there:
- xllama #655: Qwen3 thinking on the tool path;
- #649: a measured n_ctx above 2048 for the 8B. On a Series S (IQ3_S), the peak working set is 3508 MB at 2048, 3593 MB at 4096 with a 3840-token prompt and 3647 MB at 8192 with 7809 tokens, against a 4864 MB heap. Prefill runs at about 60 tok/s, so a full 7800-token prompt takes about 2 minutes. The catalogue moves to 8192 in xllama;
- #648: per-request reasoning control. They change the numbers, not this design. The 1.2B's failures are its capability. This ADR does not address them; a harness that drives the steps itself would be a separate ADR, and only if the `task` suite still calls for it after this one.

## Options

- **A. Recover after the fact.** Re-ask on an empty or text-only reply ("call a tool or answer"), or detect plans in the text. *Rejected:* it treats the symptom, depends on wording and language, and costs a request each time.
- **B. Make free text impossible where an action is due: a turn protocol on `tool_choice: required`, plus a checked context budget.** *Chosen.*
- **C. Drive the task from the harness** (run the tests, localise, show the model one window, ask only for the edit; Agentless, SWE-agent). *Deferred:* it is a second control path beside the general agent. It is the right tool for a model too weak to plan, which is a separate question (see Context).

## Decision

### Turn protocol

1. **Where `tool_choice: "required"` is enforced, every agent step sends it.** A task then ends only through two harness tools that act on nothing:
   - `finish(answer)`: the final answer;
   - `ask_user(question)`: a question back to the user, which ends the turn.

   Under `required`, a step can still come back without a call in two ways, and neither is an answer:
   - **`length`:** the budget ran out before the call was complete (point 9);
   - **`stop` with raw text:** the server's parser rejected the output. xllama returns it as 200 with the raw text, and so may other servers. The run ends with `stopped = "invalid_reply"`, and the text is shown labelled as such. It is never shown as an answer, and the turn is not asked again.
2. **One reply, one control call.**
   - **`finish` or `ask_user` beside other calls:** the other calls run as usual. The control call is answered with the tool error "finish must be the only call in its reply", and the loop goes on. This is the existing malformed-call path (`MAX_REPAIRS`), not a new one.
   - **Invalid arguments** (a missing or empty `answer` or `question`) go down the same path.
   - **Execution:** control calls skip permissions and hooks, since they touch nothing. They count toward `max_steps` like any step.
3. **Which models enforce it is a per-model fact, `ModelProfile.tool_choice_required`,** resolved like the other profile fields:
   - **xllama with `/v1/models` per-model capabilities (#572):** the model's `capabilities.tools`. Wherever a tool proposal is accepted, xllama always enforces `required`: the reply starts with the call, after the reasoning for a thinking model, on JSON and SSE alike (#563). Every unsupported case is a `400` before the model loads; it is never "accepted and ignored". The xllama maintainers confirmed this. `/health` `capabilities.tools` is build-wide and is not used for this.
   - **xllama without per-model capabilities:** `False`. The catalogue fallback's `tools = True` (`from_xllama_catalogue`) says a model can take tools, not that `required` is enforced, so nothing is inferred from a server's age.
   - **Ollama:** `False`. xlr already recognises it (`probe_ollama`, for `owned_by` `library`/`ollama`), and its OpenAI layer accepts the field and ignores it.
   - **Other `openai` backends** (OpenAI, llama.cpp, vLLM): `True`, since `required` is part of the API they implement.
   - **Override:** `[models."<id>"] tool_choice_required = …` covers a server xlr cannot tell apart.
   - **Where it is `False`:** the loop works as today, and a text reply is the answer.
4. **One stored form.** `finish` and `ask_user` exist only inside a run.
   - **Saved history:** the answer or question is saved as an ordinary assistant text message (`{"role": "assistant", "content": answer}`), never as the control call. During the run, the control call is not sent back to the model: the run ends on it.
   - **Readers:** the readers that know only text answers keep working unchanged:
     - `plain_messages` (`-t none`, chat mode);
     - the REPL's `/history`;
     - the web client's history;
     - sessions read by older xlr versions;
     - the next turn's prompt.
   - **Single consumer:** there are not two kinds of answer to handle downstream. The protocol is how a turn ends, not what a turn leaves behind.
5. **What users see.**
   - **Answer and question:** the REPL, `xlr run` and the daemon's `final` event show `answer` as the reply. `question` is shown as a question, with `stopped = "asked"`; `xlr run` exits 0 and `-o json` reports `"stopped": "asked"`.
   - **Delivery on xllama:** a reply with tools already arrives whole ("buffers generation", `docs/api-endpoint.md`), so nothing visible changes.
   - **Delivery on `openai` backends that stream tool-call arguments** (llama.cpp, vLLM): the answer arrives whole at the end instead of streaming as text. That is the cost of the protocol on those backends, and the measured variant in point 7 is where it is weighed.
6. **The control tools are always offered.**
   - They are added by `Agent`, outside BM25 retrieval (`max_tools` counts the others), and they count in the context budget.
   - The context-error recovery that drops tools never drops them; it drops from the retrieved ones.
   - Their names join the `reserved` set MCP names are checked against (`cli/agent.py`), so an MCP tool called `finish` is exposed as `<server>_finish`, by the existing mechanism (`mcp.exposed_name`).
7. **Where the protocol starts, and reasoning sent back, are measured, not assumed.** `xlr model eval --variant` gets one entry per combination:
   - `protocol-required`: `required` from the first step;
   - `protocol-after-call`: `auto` on the first step, `required` once the task has made a call;
   - `protocol-required-reasoning`: as `protocol-required`, with the current run's reasoning sent back.

   On reasoning: the LFM2.5 template re-renders the current turn's reasoning, and xllama renders past assistant turns as sent. Reasoning sent back lives only in the run's own requests: it is never saved (point 4) and never sent after the run.

   The default is the entry that passes more of `--suite task` with no regression on `v1` beyond noise (`--repeat 3`, `--compare` per case). It is recorded here as an amendment, with the numbers.
8. **The `v1` eval scores what the user sees.** Under the protocol, the runner maps the reply:
   - **`finish(answer)`:** no call, reply `answer`;
   - **`ask_user(question)`:** no call, reply `question`, and `asked` for `missing_param`.

   So the irrelevance, abstention, environment and multiturn cases keep their meaning, and "no regression on `v1`" is a real comparison. Under `protocol-after-call`, the first step is unchanged, so `v1` mostly checks that nothing else moved.

### Outcomes and budget

9. **Truncation is its own outcome.** `length` with no complete call ends the run with `stopped = "truncated"`:
   - **Agent path:** this happens whether the backend enforces `required` or not.
   - **`-t none`:** a chat reply cut off at `length` is truncated too. Its partial text is kept and shown, as today.
   - **`xlr run`:** exits 1, as for every stop before an answer (README, «exit codes»); exit 5 stays "stream cut off".
   - **REPL, web client, daemon:** they show the message, and the daemon's `done` event and `STOPS` carry it, together with `invalid_reply` and `asked`.
10. **The reply budget is checked against the server's own counts.**
    - **Calibrated count:** inside a run, the request at step *k* > 1 is counted as step *k−1*'s `usage.prompt_tokens` plus an estimate of the messages appended since. This applies only when the fitted request starts with exactly step *k−1*'s fitted messages and the same tool schemas.
    - **Otherwise the estimate:** the first request of a run, after `fit` stubs or drops messages, and after a tool-set change. Nothing is cached across runs, so a model switch, a compaction or a cwd change cannot leave a stale count.
    - **Floor:** `reply_floor` is `reply_reserve(max_tokens)`, the server's own minimum, for every model. For a reasoning model `max_tokens` is first raised to 512 (`reply_budget`, unchanged).
    - **Check before sending:** if `prompt + reply_floor > n_ctx`, history is fitted with `fit` to the exact room. If it still does not fit, `ContextBudgetError` says how many tokens are missing (exit 1), and no request is sent.
    - **Request:** it never asks for more than `n_ctx − prompt` (`request_budget`).
    - **The server stays the authority:** if it still answers with a context error, the existing recovery (fewer tools, then compaction) runs as today.

## Evidence, 2026-11-27

A throwaway spike, never merged, sent `tool_choice: "required"` with `finish`/`ask_user` stubs on every step and logged xlr's prompt estimate next to the server's count. Setup: xllama 1.10.0.2117, lfm25-8b-a1b, n_ctx 2048, `--suite task --repeat 3`, and `v1` `--only irrelevance` and `--only abstention` once each.

| | Base | `required` + `finish` |
| --- | --- | --- |
| task cases passed | 4/21 | 7/21 |
| runs ending on text (plans, calls as text) | 13 | 0 |
| runs ending on `length` | 8 (5 empty) | 12 (11 empty) |
| empty requests, all of them `length` (`empty_steps`) | 5/84 | 11/98 |
| `v1` irrelevance | 26/26 | 20/26 (6 call `read_file` or `grep` instead of `finish`) |
| `v1` abstention (plain chat, no tools) | 9/21 | 9/21 |

What it settles:

- **Point 1 works.** Plans written as text disappear, and tasks passed go from 4 to 7. Once an action is due, the limit is the budget: the model must reason, then call, inside 2048 tokens.
- **Point 10 is the next lever.** Over all 182 requests, `estimate_tokens` overestimates the prompt by a median of 1.25× (1.18–2.08×). At about 1000 prompt tokens that leaves roughly 250 tokens a step unused. Budget and outcomes therefore come first. The server side adds n_ctx 8192 for this model (#649; peak 3647 MB of 4864) and a reasoning budget (#648).
- **Point 3: `required` from the first step costs direct answers** (irrelevance 26 → 20). `protocol-after-call` is the variant to measure next; it keeps step 1 under `auto`, where a direct answer is a text reply. Abstention runs without tools and is unaffected either way.

## Amendment, 2026-11-27: a ceiling and streaming (points 9–10)

On xllama 1.11 (n_ctx 8192 for lfm25-8b-a1b), one tool proposal of the `task` suite held the console for 436 s. The cause was the old `request_budget`, which gave a reasoning model the rest of n_ctx: 6084 tokens, of which it used 4439. Decode slows as the context fills, from ~13.7 tok/s at 2k to ~7.7 at 6k. The request was JSON, so nothing came back until the end. The client gave up at `timeout_s`, and the next requests got `503 busy` until the console finished.

This adds two decisions to point 10:

- **A ceiling for reasoning replies.** A reasoning model's reply, thinking included, gets at most `REASONING_REPLY_TOKENS` (1536, about two minutes on the console), or a larger `--max-tokens`. The request is never more than the room the prompt leaves. When xllama ships a per-request reasoning budget (#680, reported per model in `/v1/models` capabilities), the ceiling splits into thinking and answer through that field. Until then `max_tokens` is the only cap the contract guarantees.
- **Only a count grounded in the server's refuses.** The estimate runs 1.2–2x high, so with it alone the request goes to the server, which counts exactly. A calibrated count needs a server whose `prompt_tokens` is the whole prompt: one that reports `cached_tokens` (Ollama with its cache reports only what it evaluated). `ContextBudgetError` says `param="tools"` when dropping the schemas could make room, so recovery tries fewer tools first.
- **Every reply streams on xllama.** `complete()` sends `stream: true` when `/health` reports `tools_stream`. A stream carries keepalives every 5 s, also during a buffered tool proposal (#594). A failed SSE write aborts the decode: the xllama gates measured 9 s from disconnect to free slot. A JSON request is never aborted, so streaming is what lets a cancelled or timed-out turn give the console back.

## Amendment, 2026-11-29: what the C1 measurements change (points 2, 7)

Two measurements after the budget and outcomes shipped. Both runs use lfm25-8b-a1b at n_ctx 8192, `--suite task --repeat 3`, with the console reserved and the package logged at the start and end of each run.

**C1 on xllama 1.11.0.2359.** 6/21 passed: inspect 6/6, fix and change 0/15. Six runs stopped `truncated` at the 1536 ceiling. Over the run, the calibrated count is a median 1.04× the server's count, down from 1.25× for the estimate. No request got `503`. So the budget now holds, and plans written as text are again the main failure.

**Environment block on and off, xllama 1.11.0.2473.** Base is the default `<environment_context>` user message; `env-off` has no block.

| | Base | `env-off` |
| --- | --- | --- |
| task cases passed | 7/21 | 8/21 |
| fix | 1/9 | 4/9 |
| inspect | 6/6 | 4/6 |
| `task_verified` (fix and change) | 2/15 | 4/15 |
| runs ending on a `{"analysis": …}` plan | 7 | 1 |
| runs ending `truncated` | 3 | 7 |
| runs ending `error` (repeated invalid calls) | 0 | 2 |
| runs ending `max_steps` | 1 | 0 |
| median seconds per case | 93 | 167 |

- **What is measured.** The block is strongly associated with the plans written as text: 7 against 1 (Fisher's exact test, p ≈ 0.045, one run of three trials per arm, so borderline). The plans match Terminus-2's reply format (`analysis`, `plan`, `commands`). The likely reason is that a tagged environment block reads like the start of an agent-benchmark transcript to this model. That reason is an inference, and the effect needs the C2 runs to confirm it.
- **What is not settled.** Without the block, more runs act, then run out of room: 7 truncated against 3. `task_verified` 4/15 against 2/15 is within noise (p ≈ 0.65). Inspect drops from 6/6 to 4/6. In one of the two failures the model made no tool call and answered that it had no information about the project; the block's working directory may be what it was missing, but that is an inference. The other failure read the files and gave an incomplete answer.
- **What follows.** Turning the block off would trade one failure for another, so the default stays. Under `protocol-required` a plan written as text can no longer end a task (point 1). Under `protocol-after-call` it still can on step 1: one of the base run's 7 plans came before any call (`task-addtest-it`). Whether the block still costs anything is a question for the C2 variants, measured against the protocol and not on `auto`.

These results and the published guidance on forced tool use revise three decisions:

1. **Point 2: the control tools' schemas are strict.**
   - `finish` takes one `answer` string; `ask_user` takes one `question` string.
   - Each argument is in `required`, with `minLength: 1` and `additionalProperties: false`. The server's grammar then builds a call that has its argument, where the server applies the schema (llama.cpp does).
   - The client check in point 2 stays, for servers that do not apply the schema.
2. **Point 7: `protocol-after-call` is the candidate default, and `protocol-required` is its control.**
   - The spike measured `required` from the first step at irrelevance 26 → 20: on step 1 a direct answer is a text reply, and `required` forbids it.
   - Clients that force a tool call usually reset it to `auto` once a call has been made, so the model can answer. The OpenAI Agents SDK does this by default (`reset_tool_choice`) to avoid loops. Here, `finish` already gives a forced run a way out, so the reset is not needed for that. `protocol-after-call` goes the other way: `auto` on step 1, where a direct answer is right, and `required` once the task has started acting, where a plan written as text is the failure.
   - Both are measured. The candidate wins only on the numbers.
3. **Point 7: `protocol-required-reasoning` is dropped.**
   - At n_ctx 8192 the reply budget is the second failure after plans written as text: 3 to 7 runs in 21 end `truncated`, and more when the model acts instead of writing a plan.
   - Reasoning sent back adds hundreds of prompt tokens a step and slows decode as the context fills.
   - A variant whose cost is already the measured bottleneck is not worth a console slot. It can come back if the reasoning budget (#680) frees room.

The measurements for C2 follow from this:

- **Variants:**
  - `protocol-after-call`, `protocol-required` and base, on `--suite task` and `v1`, `--repeat 3`, compared per case;
  - `protocol-after-call` with `env-off`, so the protocol and the environment axes are measured together.
- **Instruct models:** the same cases on models without reasoning that the catalogue offers with tools. This tells whether the remaining failures come from reasoning eating the budget or from the model's ability.
  - `lfm25-1.2b-instruct` against `lfm25-1.2b-thinking`: the same family and size, so the pair isolates reasoning;
  - `llama32-3b` and `lfm2-2.6b`: larger instruct models from other families, for comparison with the 8B.
- **Reasoning budget (#680):** when `/v1/models` reports it, the 1536 ceiling becomes a reasoning budget plus room for the call: `max_tokens` = budget + the answer's share. A thinking model then always has tokens left to emit the call. This is the fix for `truncated`; a larger ceiling is not, because it only makes each request slower (see the amendment above).

## Amendment, 2026-11-29: the C2 measurements keep `auto` as the default (point 7)

The protocol of points 1–8 ran behind the eval variants (`protocol-after-call`, `protocol-required`) on xllama 1.11.1.2552: lfm25-8b-a1b, n_ctx 8192, `--suite task --repeat 3`, with the console reserved and the package logged at the start and end of the run. Base runs `auto`, the default.

| | Base (`auto`) | `protocol-after-call` | `protocol-required` |
| --- | --- | --- | --- |
| task cases passed | 7/21 | 5/21 | 6/21 |
| fix | 1/9 | 3/9 | 3/9 |
| change | 1/6 | 0/6 | 0/6 |
| inspect | 5/6 | 2/6 | 3/6 |
| `task_verified` (fix and change) | 2/15 | 5/15 | 3/15 |
| `task_finished` | 14/21 | 8/21 | 8/21 |
| runs ending on a plan written as text | 5 | 1 | 0 |
| runs ending `truncated` | 4 | 7 | 9 |
| runs ending `asked` (on step 1) | 0 | 2 (2) | 4 (3) |
| runs ending `max_steps` or `doom_loop` | 0 | 4 | 0 |
| completion tokens, all runs | 30.5k | 34.2k | 41.8k |
| median seconds per case | 88 | 139 | 161 |

On `v1`, base against `protocol-after-call` (`--repeat 3`): irrelevance 78/78 in both, so `auto` on step 1 keeps direct answers (the spike's `required` had dropped them, 26 → 20). missing_param 18/18 against 16/18: in one trial, `missing-2` and `missing-3` got a call (`read_file`, `grep`) where base asked for the argument or listed the folder.

- **What is measured.** The protocol does what point 1 designed it for: plans written as text go from 5 to 1 under `protocol-after-call` (the one came on step 1, where it is still allowed; p ≈ 0.18) and to 0 under `protocol-required`. Over runs taken as independent that is p ≈ 0.048, but the 5 come from 3 of the 7 cases; per case, 3/7 against 0/7 is p ≈ 0.19. Every truncated run, in all three arms, stopped at the 1536 ceiling with the reply all or nearly all reasoning. Under a forced choice the model calls and reasons more: 104 (`protocol-after-call`) and 99 (`protocol-required`) tool calls against 79, control calls included, over about the same number of requests (101 and 100 against 94); 30.2k and 38.1k reasoning tokens against 25.3k.
- **What is not settled.** `task_verified` 5/15 against 2/15 is within noise (p ≈ 0.39), as are the drop in `task_finished` (p ≈ 0.12) and the rise in `truncated` (4 to 9, p ≈ 0.18). One case moves cleanly: `task-fix-crash-en` passes 3/3 under both protocols, 1/3 on base.
- **New failures.** Two kinds appear only under the protocol:
  - Asking before acting: `ask_user` on step 1, before reading anything (5 runs), and one `protocol-after-call` run that ended `done` on step 1 with the same question in prose. The rows did not keep the question. #87 fixes that: an `asked` row records it, and only a `done` run can pass `answer`.
  - Under `protocol-after-call`, runs that keep calling tools and never `finish`: 2 at `max_steps` on an inspect case, 2 at `doom_loop` on `task-addtest-it`.

**Decision.** By the criterion of point 7 (`task_verified` up beyond the noise, `v1` not worse), neither protocol wins, so the default stays `auto`. The protocol stays in the code behind the eval variants, measured and not exposed as a user setting.

The plans are gone, but the runs that ended on them mostly fail elsewhere now. Paired by case and trial, 4 of base's 5 plan runs end `truncated` under `protocol-required` (the fifth ends `asked`). Under `protocol-after-call`, 3 end `truncated`, 1 at `doom_loop` and 1 is still a plan. A forced choice makes the model reason more, so the protocol brings it to the ceiling sooner. The reasoning budget (#680) is the fix for that ceiling, so it comes next. The protocol is measured again when `/v1/models` reports `reasoning_budget: true`:

- the same three arms, plus `protocol-after-call-env-off`, which this slot did not reach;
- the instruct models of the amendment above, where reasoning cannot eat the budget.

Then the new failures can be told apart:

- if `ask_user` on step 1 and the runs that never `finish` remain once the budget leaves room, they come from the tool descriptions and the model;
- otherwise they come from the ceiling.

## Consequences

- **Order of the work:**
  1. budget and outcomes (points 9–10), which change no successful run;
  2. the protocol (points 1–8), behind the variants first, then the default chosen with the numbers here: `auto` stays, until the reasoning budget (#680) is measured (see the last amendment).

  The per-request trace in eval rows (`empty_steps`) shipped with #78.
- **Tests:**
  - the fake xllama (`tests/fakes/xllama.py`) learns `required` (a marker answers with a `finish` call) and per-model `capabilities.tools`;
  - unit and e2e tests cover `finish`, `ask_user`, a control call beside others, invalid arguments, `invalid_reply`, `truncated` and `ContextBudgetError`, in-process, through the daemon and with `-o json`;
  - calibration after a `fit` that drops messages, and the context-error recovery keeping the control tools;
  - a session saved under the protocol read by `plain_messages`, `/history` and the web client.
- **Docs:**
  - README: the protocol, the override for servers that ignore `required`, the `stopped` values `truncated`/`invalid_reply`/`asked` and their exit codes;
  - ARCHITECTURE: the agent loop and the budget;
  - ROADMAP and CHANGELOG, including the new `-o json` `stopped` values, in the PR of each part.
- **What stays:** one loop for backends that do and do not enforce `required`, differing only in how a step may end. One stored form for answers. The server's context error as the last word.
- **Out of scope:**
  - retries and text heuristics (option A);
  - a harness-driven mode (option C);
  - server-side fixes: xllama #649 (n_ctx), #655 (Qwen3 thinking on the tool path) and #648 (per-request reasoning control).

  xlr reads the server-side fixes through capabilities when they ship, in this same design. For #648 this design needs a **token budget** (`reasoning_budget_tokens`, llama.cpp's own field): point 10 knows how many tokens a reply has, so the client can leave room for the call after the thinking. A qualitative `reasoning_effort` cannot do that.

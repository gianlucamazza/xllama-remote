# Roadmap

## v0.16.0 (released 2026-12-03)

An experience ledger records turns that could train the console's model with the evidence of how they went, and sends only the named candidates as preference samples (xllama #1110; #202). `xlr train status` shows what the last on-device run trained on: the samples' hash and how many were read, used and skipped (xllama #1107).

## v0.15.0 (released 2026-12-02)

xllama #1076: a trained model that is a LoRA adapter applied at load to its catalogue base is shown as one (`model ls`: `LoRA on <base>`; `model show`: the weights line). Each on-device training run now publishes its own id.

## v0.14.0 (released 2026-12-02)

The harness fixes read from the Series S eval: tools offered only when the request needs them, retrieval without function words, plain chat without cwd/git facts, eval suite v1.1. Shell confinement is shown to attached clients, atomic tool writes, token rotation without restart, and CI on Windows and macOS.

## v0.13.1 (released 2026-12-02)

`xlr model show` prints where the environment block goes.

## v0.13.0 (released 2026-12-02)

The environment block's placement is a property of the model, chosen by eval; lfm25-350m puts it in the system message (suite v1 on Series S: 215/320 against 181/320) (#169).

## v0.12.2 (released 2026-12-02)

/model shows what the console measured (tok/s, peak MiB), the format, the size and the recommended model (xllama #1064; #167). The terminal and web pickers also show the console catalogue’s use suggestions, informed by the [xllama benchmark guide](https://github.com/gianlucamazza/xllama/blob/main/docs/benchmarks.md).

## v0.12.1 (released 2026-12-02)

A model the console reports cannot call tools runs without them, and the picker and header say so (#165).

## v0.12.0 (released 2026-12-02)

Models trained on the console say so and what they were trained from (xllama #1072; #163); a new daemon turn queues for the console instead of a 503 (#159); PyPI-first README (#160); the built package is smoke-tested as installed before publishing (#161).

## v0.11.3 (released 2026-12-01)

The README renders on PyPI: absolute image URLs, the project banner, and Source, Changelog and Releases links (#158).

## v0.11.2 (released 2026-12-01)

Public-release preparation: PyPI upload allowed, releases from a `v*` tag through trusted publishing, `NOTICE`, docs for a public repository (#155, #156).

## v0.11.1 (released 2026-12-01)

`xlr train status` shows the samples by origin and whether LAN samples train the console's model (xllama #929; #153).

## v0.11.0 (released 2026-12-01)

Download suggestions come from the console's `GET /api/catalog` (size, whether a pull would pass now; none on older consoles, with the reason); the model picker shows what each model can do, models outside the catalogue, and where each sampling value comes from (#151).

## v0.10.0 (released 2026-12-01)

The system prompt names the model and says it runs in xlr (#149): gemma4-e2b identity 6/8 → 8/8, lfm25-8b-a1b invented makers 5/8 → 1/8, v1 unchanged within noise. New `persona` eval suite.

## v0.9.0 (released 2026-11-30)

Pickers in the fullscreen chat fill the screen, scroll from their real height and take the mouse (#143); ARCHITECTURE and the README match xllama's LAN API again (#142).

## v0.8.1 (released 2026-11-30)

`xlr train status` says why the last job failed and shows the retention gate's readings (xllama #896) (#140).

## v0.8.0 (released 2026-11-30)

Long chats on a small context (#138): when the history overflows, past environment blocks go before any turn. gemma4-e2b at n_ctx 2048, replayed 15-turn chat: 4.2 s per turn instead of 18.4 s (median). Compact blocks, a whole small tool profile and lazy CLI imports were measured and not adopted (Ruled out).

## v0.7.0 (released 2026-11-30)

A code review in six steps (#131–#136):
- **security**: `deny` reaches the files `grep`/`list_dir` walk, `allow_shell` cannot be steered outside the working folder, a timed-out `pre_tool` hook blocks;
- **correctness**: stable-cut edge cases, an update/clear race in the daemon, one plain-chat path for `xlr run` and the REPL, JSON for every daemon error, a bounded web reconnect, unwrapped output;
- **organization**: `cli/run.py` split, `agent_types`, daemon codes and turn log, one atomic writer, dead code removed;
- **tests and CI**: `tests/support/`, no fixed sleeps, timeouts, parallel CI with coverage, stricter lint, no `type: ignore`/`noqa`.

## v0.6.0 (released 2026-11-30)

Context management, adopted only where measured on the console (#129): a stable context cut once a history overflows (gemma4-e2b: 69% of the prompt from the cache instead of 42%, 7.8 s per request instead of 20.3 s), `/status` history size by part, and the `recall` eval suite, which ruled out automatic summaries (1/8 against 0/8, at 20 times the time).

## v0.5.0 (released 2026-11-30)

The fullscreen chat, completed in six measured steps:
- **robustness** (#122): a log file instead of tracebacks over the screen, UI errors that keep the chat running, state changes recorded in the conversation, warnings with their own label, prompt Esc, queued approvals;
- **model picker** (#123): `[default]`, ordered rows, names and sizes, richer details;
- **transcript** (#124): Ctrl+O for whole tool outputs, tool activity on resume, highlighted code;
- **navigation** (#125): Ctrl+F, line scrolling, context and cache in the status line, `/copy` (OSC 52), Ctrl+X Ctrl+E, persistent drafts;
- **sessions** (#126): `/sessions` and `/new` inside the chat;
- **speed** (#127): lazy layout and an incremental streaming preview, measured with `scripts/bench_transcript.py` (resize of 200 exchanges 601 → 29 ms).

The fullscreen footer stays duration-only on purpose: token counts are in `/status`, and context and cache in the idle status line.

## v0.4.0 (released 2026-11-30)

The model chosen with `/model` or the picker is saved as the default for the next start, and `xlr model use [ID]` shows, sets or clears it from the command line (#119, #120). `-m`, `XLR_MODEL` and the web client stay per-run or per-session. A saved default that is gone falls back to the backend's default with a note.

## v0.3.2 (released 2026-11-30)

Fixes only (CHANGELOG `[0.3.2]`): an empty model reply is reported instead of ending the turn in silence (#115), `list_dir` in a home workspace counts dotfiles as hidden, not protected (#116); httpx 0.29 and typer 0.29.3 in `uv.lock` (#110).

## v0.3.1 (released 2026-11-29)

Fixes only (CHANGELOG `[0.3.1]`): bounded file reads (#98), no orphaned shell or hook processes and a prompt cancel (#100), daemon leases, event loop and memory (#102, #107), `/health` read again after a failure (#103), the web client's `max_tokens` note (#104), fullscreen error reports (#108); CI now runs the sandbox and web-client tests (#106).

## v0.3.0 (released 2026-11-29)

- **Multi-step tasks, measured** ([ADR 0003](adr/0003-agent-turn-protocol-and-context-budget.md), accepted):
  - a reply budget with a ceiling that never exceeds the context, checked against the server's own counts, and `truncated` as an outcome of its own (#83);
  - the turn protocol (`finish`/`ask_user` on `tool_choice: required`) behind eval variants, with `auto` as the default until the reasoning budget is measured (#87, #90).
- **Prompt warm-up on xllama** (#92, #97): the REPL and the daemon have the console prefill the next turn's opening while you type. The first turn on qwen3-4b went from 32.1 s to 2.0–4.0 s.
- **Fullscreen chat** (#84, #85, #88): transcript, fixed editor, live turn status, command panels, a profile selector for `/tools`, approvals for a chat's workspace edits, trust for the home workspace.
- **Daemon follow-ups**:
  - hooks run in the session's folder (#89);
  - idle sessions are closed (#93);
  - `xlr run`'s limits go with the turn (#96);
  - the web client switches model and tools and deletes a session (#95).
- **Network:** a LAN console is never reached through the environment's proxy, and its CA settings still apply (#94).

## v0.2.0 (released 2026-11-27)

- Every LAN API endpoint as a command: `health`, `model ls`/`show`/`pull`, `run -t none` (chat), `embed`, `image`, `train status`/`prefs`
- Config profiles; `--json` on read commands; stable exit codes; `xlr doctor`
- 503 retry before a reply starts; truncated-stream detection; route-vs-model 404s
- Resumable JSONL sessions (`-c`, `--cid`, `--save`, `xlr sessions`)
- Client-side context budget and compaction for 2048-token models
- Agent harness: `xlr run`, tool profiles, permission engine, hooks, guards
- The REPL (bare `xlr`) with slash commands, multiline editing, history search, completion, request progress, session selection, tool approvals, and streamed chat and agent previews
- Live contract suite (`tests/live`, gated by `XLR_LIVE_BASE_URL`)

## Also in v0.2.0

- **Per-model sampling from the console** (#74, [ADR 0002](adr/0002-scalable-structure.md)): on consoles with `/health` `model_sampling` (xllama ≥ 1.11) each model's values come from `/v1/models` and requests carry only explicit overrides (`[models."<id>"]`, `--temperature`, `ModelProfile.with_overrides`); checked on 1.10.0.2045. The catalogue's sampling remains the fallback for older consoles.
- **Local runtime daemon** ([ADR 0001](adr/0001-local-daemon.md), #38–#47): `xlr daemon start` (#50) on loopback (or a private LAN address with `--allow-lan`) with HTTP+SSE and an always-required bearer token. In-process `SessionRuntime` (#49); sessions and turns over the API (#52); tool approvals asked of the attached client, denied when nobody answers (#55); one controller per session and one console request at a time (#58); `xlr`, `xlr sessions resume` and `xlr run` with tools attach to it automatically and `xlr attach [ID]` explicitly, `--no-daemon` opts out (#61); `--allow-lan` (#62); a thin web client for a phone (#64). A fake xllama and end-to-end tests run all of it in CI without a console (#65).
- **Scalable structure** ([ADR 0002](adr/0002-scalable-structure.md)): tested layering (`tests/test_layers.py`), `cli/common.py` split into `state`/`agent`/`trust`, wire types in `api/wire.py` (#56); the eval suite as a package with a check registry (#59).
- **Any OpenAI-compatible backend** (Ollama, llama.cpp, LM Studio, vLLM, OpenRouter): `backend`, `api_key_env`; `ModelProfile` resolves each model fact from overrides, the backend, models.dev, the xllama catalogue and defaults (`xlr model show`).
- **Reply language** as an explicit setting (`language`, `--lang`, `/lang`, `"system"`), measured by `language_match`.
- **Workspace trust** (`xlr trust`, first-run question, including the home directory).
- **OS sandbox** for `run_shell` on Linux (bubblewrap: system dirs read-only, no home, no sockets, no network, writes only in `--cwd`).
- **Summarising `/compact`** (the model summarizes older turns; `/compact trim` keeps the mechanical ladder).
- **MCP client** (official SDK; stdio and Streamable HTTP; risk `mcp`, `allow`/`deny` per tool).
- **`xlr discover`** (private ranges ≤1024 addresses, `/health` must say xllama).
- **Tool use measured per model**: `xlr model eval` (126 cases, BFCL-style categories, `--save`/`--compare`/`--variant`). The system prompt, tool descriptions, environment placement and reply language were tuned from it. lfm25-8b-a1b on the console (1.8.1.1819) passed all 79 cases the suite had then. That suite scores one step; `--suite task` scores multi-step tasks on their outcome, the measure for the agent-loop work on small-context console models (n_ctx 2048).
- **Tool selection per turn**: instead of a keyword router (removed), BM25 retrieval (`harness/tool_retrieval.py`) keeps `list_dir`/`read_file` and picks the rest of `max_tools` from name, description and parameters. It only runs when a profile is larger than `max_tools`. On the local LFM2.5-1.2B (llama.cpp, 2026-11-25), retrieval recall is 62/68 on the suite and 17/23 on the `retrieval` cases (12 MCP-style tools). The misses are wording or language mismatches ("meetings" for `list_events`, "scarica" for `fetch`). With `--variant extra-tools`, every case carries those 12 tools; the score was 71/102 without them and 76/102 with them, inside run-to-run noise, so no measurable distraction.
- **Web tools** (`web_search` via SearXNG/Brave, `web_fetch` public-only with URL provenance, BM25 passages). On the local LFM2.5-1.2B (llama.cpp, SearXNG on localhost, 2026-11-26): the 12 `web` cases score 8–9/12 over two runs. The 1.2B answers fresh-fact questions from memory (Sanremo, Node.js version) and calls `get_current_time` for "minutes in a day". A web line in the system prompt and a "current information" tool description both scored 7/12, so neither was kept. The whole suite: a first run gave 85/114 without web tools and 81/114 with them on every case (`--variant web`, web tools last), so they were kept to `-t web`. A second run, with the web tools in the default profile's order (before `get_current_time`), gave 79/114 and 83/114: the difference is within run-to-run noise. A `[web]` table now puts them in the `read`, `edit` and `shell` profiles too, and `in_profiles = false` opts out. Without `[web]` the default stays offline.

- **Actionable tool errors** (as Anthropic's tool-writing guidance recommends): a missing argument says "do not guess; ask the user", a `read_file`/`edit_file` path that is a directory or does not exist points to `list_dir` or asking. Measured on the local LFM2.5-1.2B (llama.cpp, 2026-11-26, `missing_param`, 8 trials, seeds 0–7): the model never leaves an argument out, it invents one (`path="."`, `"current directory"`, `pattern="pattern"`), so the missing-argument text never fires; after any tool error it asked the user in 4/21 cases with the old messages and 5/19 with the new ones, and the first-call pass rate was 8/48 both times. No measurable effect on this model; kept because it costs nothing and tells larger models what to do. The same seeds gave different outcomes across runs (llama.cpp is not bit-exact), which is why the eval now has trials.

- **Prompt reuse**: the environment block is stored with each turn and retrieved tools keep profile order, so requests are append-only. Once the history overflows, the context cut is stable (`FitState`, #129): measured with `scripts/bench_context_cache.py` on gemma4-e2b, 69% of the prompt is reused from the console's cache instead of 42%, and a request takes 7.8 s instead of 20.3 s (median). Local LFM2.5-1.2B, 8 turns: 6148 → 1835 tokens evaluated, per turn ~113 instead of 592–912. Accuracy: the requests of single-turn cases are unchanged byte for byte; multi-turn cases with stored blocks (`--variant env-history`, 14 cases × 5 trials) 86% vs 89%, change −3% (95% CI −11%…+6%; 1 case better, 3 worse, sign test p = 0.63): within noise.
- **Ruled out, with reasons**:
  - system prompt wordings (persona suite, 2026-11-30): "the AI model behind xlr" (lfm25-8b-a1b: "developed by xlr") and an informal-address line "(tu, du, tú)" (gemma4-e2b wrote "du" in Italian; it said "tu" 8/8 without it);
  - a second "small" model for `/compact`: on a single slot it evicts the conversation's cached prefix, and Claude Code and opencode do not route compaction to their small model either;
  - client-side grammars / JSON schema: xllama exposes none (it constrains tool calls from the model's own template), and studies find constraints fix format errors, not wrong tool choices;
  - `cache_prompt` and other llama.cpp request flags: xllama ignores them and reuses the prefix on its own;
  - a `<tools>` line in the environment block (the tools offered with each turn, `none` in plain chat) and a tool set kept across turns (add what a request matches, drop the least recently called), measured on lfm25-1.2b-instruct on the console (2026-11-26): abstention 62/63 without, 61/63 with; cached prompt tokens over a 6-turn, 16-tool conversation 25% vs 24%, the set changing 3 times in 6 turns either way. No measurable gain, so neither went in.
  - a server-side load warm-up (creating the context and running a decode right after a model load) instead of the client's prompt warm-up, measured on Series S with qwen3-4b (2026-11-29): the load takes 5.5 s and context creation under 1 s, while prefilling the ~750-token system message and tools takes about 20 s. Only a warmed prefix removes that, so the client sends it (`SessionRuntime.warm`); keeping the prefix across loads is xllama #820.
  - a system-prompt sentence against asking before acting ("When the request needs a tool, call it right away: do not ask the user for permission, or for details a tool can find"), measured on gemma4-e2b on the console (1.11.1.2785, 2026-11-30, suite v1, one trial per arm): gemma4-e2b answers with a question where a call is due in 19/81 cases ("Please provide me with the files…" instead of `grep`; 5/5 for "che cartelle e file ci sono?"). With the sentence: 126/160 against 125/160, +1% (95% CI −4%…+6%, 8 better, 7 worse, sign test p = 1.0), text instead of a call 17/81, abstention 16/21 → 12/21. No measurable gain and a regression in abstention, so it did not go in.
  - auto-compaction (a summary each time the history passes 85% of its budget, the Claude Code / Codex pattern), measured with the `recall` suite on gemma4-e2b (n_ctx 2048, 2026-11-30): a fact said early survives in 0/8 cases with the ladder alone, 1/8 with today's `/compact` prompt and 0/8 with a sectioned one (Goal/Facts/Decisions/Open/Next), at 85–96 s per case instead of 4.7 s. Repeated 150-word summaries on a 2k-context model lose the fact either way, so `/compact` stays a command; measure again with `xlr model eval MODEL --suite recall --variant compact --compare` on a larger model;
  - stubs that name the call they replace ("[result of read_file … elided; call it again]"): not measured, so not added.
  - a compact environment block (after the first, only the fields that changed: ~25 tokens instead of 91), measured on gemma4-e2b (console 1.12.0.2948, 2026-11-30): the fastest candidate for long chats (`--chat` replay 2.3 s per turn instead of 18.4 s), but multi-turn cases with stored blocks went 87% → 78% (`env-history` vs compact, 15 cases × 3, change −9%, 95% CI −22%…+2%, 3 cases worse, 1 better): within noise, leaning worse, so not adopted; measure again with more trials before reconsidering;
  - offering a small tool profile whole (all 9 tools of `all` instead of the retrieved 6 on gemma4-e2b, so the set never changes between turns): `--chat` replay 9.7 s per turn instead of 18.4 s (69% cached), but it is slower than the adopted cut (4.2 s) and lowers accuracy: suite v1 121/160 (76%) against 126/160 (79%) with retrieval, so not adopted;
  - lazy imports for a faster CLI start: `typer`, `rich` and `httpx` alone take 330 ms of the 544 ms `import xllama_remote.cli` (minimum of 20 runs); the rest is the harness and daemon modules the chat itself loads, so at most ~150 ms on `--version`/`config`/`model ls` and nothing on `xlr`, not worth scattering imports through the CLI.
  - harness changes for Italian requests after a greeting on LFM2.5, measured with env-agent-4..7 (suite v1.2, `profile: all`, a "ciao"/"hi" turn first) on the console (xllama 1.13.0.3683, 2026-12-08, 10 trials): lfm25-1.2b-instruct fails only "che ore sono?" (0/10 `get_current_time` calls, 1/10 correct), while "che giorno è oggi?" and both English cases call 10/10. lfm25-350m calls 1/10 in Italian for both the time and the date, and answers English from the environment block (9/10 and 10/10 correct). A probe on the 1.2b (3 trials) narrows it further. With no history, every Italian phrasing calls 3/3. After a bare "ciao" echo, only "che ore sono?" gets a refusal ("Non ho informazioni su orari…"). After "Ciao! Come posso aiutarti oggi?", it answers from the environment block. This is a model behaviour on one canonical phrase, in a language its card does not list (xlr already warns when the chat starts), not a retrieval miss: the offered tools are the same as for "what time is it?". The published fixes for weaker tool calling outside English are training-side (MLCL, TUCAN). Ruled out as well: `mirror` (350m 22/40 against 20/40), `lang` (no gain at 4 trials), and an error text that ends "call it with {}" for tools without arguments (21/40; no call was refused in those 160 runs, so there was nothing for it to fix);
  - the model card's sampling (temperature 0.1, top_k 50, repetition_penalty 1.05) for lfm25-350m and lfm25-230m, which run on the server defaults (0.8, 40, 1.1) while the 1.2B and 8B carry their card values in the xllama manifest. Measured with `scripts/console/card_sampling_eval.py` on the console (xllama 1.13.0.3683, 2026-12-08, suite v1.2, 109 cases × 2 trials per arm). lfm25-350m: 59% → 61%, change +0.028 [−0.037, +0.096], 20 cases better and 17 worse, p=0.74. Abstention rises from 17/42 to 29/42 and chat from 7/20 to 11/20, but short messages fall from 21/24 to 13/24 (calls to `read_file` on "ok" or "grazie" go from 3 to 11), and the Italian time question does not improve. lfm25-230m: 40% → 44%, change +0.037 [−0.037, +0.115], 28 better and 25 worse, p=0.78, with short messages falling from 13/24 to 9/24. Within noise on both models, with a regression on a category people use, so the manifest keeps the defaults;
  - the turn protocol as the default on the small LFM2.5 models, measured with suite v1.2 (164 cases × 2 trials) on the console (xllama 1.13.0.3683, 2026-12-08). lfm25-1.2b-instruct under `protocol-required`: 80% → 87%, change +0.073 [+0.015, +0.128], 22 cases better and 8 worse, p=0.016. single goes from 40/46 to 46/46, multiturn from 22/30 to 30/30 and web from 18/24 to 24/24, but a forced call removes two behaviours people rely on. With an argument missing, it calls `read_file(".")` instead of asking (missing_param from 10/12 to 6/12), and after `get_current_time` it writes the question back ("What time is it right now?") instead of the hour (environment from 23/28 to 19/28, env-agent-5…7 broken). It also lists the directory on short messages (23/24 to 21/24). `protocol-after-call` on the 1.2b: −0.003 [−0.049, +0.040]. lfm25-350m: `protocol-required` +0.058 [−0.006, +0.125], p=0.08, and `protocol-after-call` −0.015 [−0.055, +0.024], both within noise. So `auto` stays the default; a `required` that keeps a way to ask and to answer after a call is the variant to measure next;
  - another wording of the reply-language line, after "dimmi le news di oggi su ukraina" was refused with `language = "it"`. Measured on lfm25-1.2b-instruct on the console (xllama 1.17.0.4149, 2026-12-31), against today's "Reply in Italian.": the long line (`lang-full`) and a separate "# Language" section. it-tools (90 cases × 3): 205/270 today, 205 long, 201 section, 198 with no language line. Suite v1 without its English cases (× 2, minus the 15 cases a console restart broke in the baseline arm): long +2.9% [0%, +6.4%], p=0.13; section +1.2% [−3.5%, +5.8%]; no line +7.6% [0%, +15.1%], p=0.08, but replies then leave the user's language (language match 82/101 against 119/120). All within noise, so the short line stays. The refusal belongs to that phrasing: as a first message it calls `web_search` 5/5 without a language line and 0/5 with any of the three, and after a "ciao" 0/5 with all four; "cerca sul web le ultime notizie sull'Ucraina" calls it 10/10 in every arm. Forcing `web_search` when the request matches it was not adopted: it would hide a model's refusal behind a client rule;
  - an open schema for tools without arguments (`{"type": "object", "properties": {}}` instead of `required: []` and `additionalProperties: false`), although the 350m sometimes copies `additionalProperties` as an argument (2 of its 10 calls in the environment cases are refused): strict function calling requires the closed form, and llama.cpp builds its grammar from the schema, so keeping one schema for every model wins. The eval's `valid` check now counts such calls as failures, and the TUI shows them as warnings (#206);
  - an Italian tool-calling LoRA on lfm25-1.2b-instruct (two runs), trained on the host (xllama #1173) on 243 samples from `scripts/train/build_tool_sft.py` (one gold turn each: a call, or text for the cases that need none) and applied as a runtime adapter. Measured with `--compare` on the console (xllama 1.13.0.3683, 2026-12-09, 10 trials): it-tools 73% → 75% (+2% [−10%, +13%], 16 better and 18 worse, p=0.86), v1.2 79% → 82% (+2% [−5%, +9%], p=0.58), persona 55% → 81% (brevity 23/80 → 80/80). The call step improves: text instead of a call falls from 110/400 to 0/400 on it-tools and from 170/750 to 60/750 on v1.2, and "che ore sono?" (env-agent-4) now calls `get_current_time` 10/10. The reply after the call does not follow: env-agent-4 and -6 miss the hour or the day (0/10 each, env-agent-4..7 20/40 against 31/40), and all 110 it-tools environment failures are such calls. Abstention with no tools falls from 196/210 to 109/210: the adapter invents a file list, answers "ls -la" as text, or quotes a page it never opened. Median time per row rises from 1.45 to 1.95 s on v1.2. Not adopted. The training set had no reply after a tool result and no case without tools. Receipts: xllama `bench/results/2026-12-09-lfm25-tools-it-lora/`. A second run added both (427 samples, #214: 128 replies after `get_current_time`, 56 plain chats without tools), measured on xllama 1.13.0.3833 with the base rerun on the same package (2026-12-09, 10 trials): it-tools 74% → 93% (+19% [+10%, +28%], 21 better and 1 worse), v1.2 81% → 87% (+6% [+1%, +12%], 28 better and 11 worse, p=0.0095), persona 58% → 79%. The answer step and abstention are fixed (it-tools environment 280/280, env-agent-4..7 37/40 against 30/40, abstention 210/210). Still not adopted: eight v1.2 cases fall from 10/10 to 0 or 3 out of 10, all because the adapter pulls toward the tools its gold calls used (`get_current_time` is 60% of them, `web_fetch` and `convert_time` none). It calls `get_current_time` for `convert_time`, `web_search` for `web_fetch`, `grep` for `read_file`, `web_fetch` with `query` instead of `url` (an invalid call), and `list_dir` or `grep` on short chat messages. Median time per row rises by about 50% (1.44 → 2.14 s on v1.2). A third run would need gold calls spread over every offered tool and short chats with tools offered that need no call. Receipts: xllama `bench/results/2026-12-09-lfm25-tools-it2-lora/`.

- **The model's bare name and maker** (xllama #961): when xllama documents them, the prompt says "The model is <name> by <maker>" instead of `display` (which carries the package), measured with the persona suite first.
- **Persona follow-ups on gemma4-e2b**, with `--repeat`: multi-turn tool cases that asked instead of calling (3 with the new prompt), Italian refusals answered in English (2).
- **Retrieval in the user's language**: the built-in tools carry everyday words in it/es/fr/de/pt (`harness/tools/keywords.py`, in `Tool.doc`: indexed by BM25, never sent). Measured offline (selection only, `max_tools` 6): the 12 new built-in `retrieval` cases (`profile: all`) went 4/12 → 12/12, the 23 MCP-style cases stayed 17/23 (a first draft with function words like "che" dropped one: "che tempo fa" pulled in the clock; "data", "tag", "now" were dropped as common English). `run_shell` and `write_file` cases pass even without the words, because zero-score ties fill the free slots in profile order. An independent probe of 55 prompts in five languages: 39/55 → 54/55, no regressions. Live on LFM2.5-1.2B: "cerca online ultime news su anthropic stocks" with `/tools all` now calls `web_search`.

## Next

- **Multi-step tasks on the console models** ([ADR 0003](adr/0003-agent-turn-protocol-and-context-budget.md), #79): a turn protocol on `tool_choice: required` with `finish`/`ask_user`, a context budget checked against the server's own counts, and `truncated`/`invalid_reply` as outcomes of their own. Measured with `--suite task` (#78); the baseline on lfm25-8b-a1b is 4/21, 9 of its failures a plan written as text. Budget and outcomes shipped in #83; at n_ctx 8192 the 8B passes 6–8/21, and its plans written as text are strongly associated with the `<environment_context>` block (7 against 1 without it, one run per arm; amendment of 2026-11-29). The protocol (C2, #87) removes those plans (5 in 21 to 0 under `required`, 1 under `after-call`), but passes no more tasks: most of those runs now end `truncated` at the 1536 reasoning ceiling, and new ones ask before acting or never call `finish`. So `auto` stays the default and the protocol stays behind the eval variants. The client now uses the server reasoning budget (xllama #680) on compatible models. The matched protocol comparison remains open in #90.

- **Download catalogue from the server** ([ADR 0002](adr/0002-scalable-structure.md), amendment 2026-11-27): done in 0.11.0. Download suggestions, `/model ID` and `xlr model pull` hints come from the console's `GET /api/catalog` (`/health` `catalog`, xllama ≥ 1.11) with download size and whether a pull would pass now; consoles without it get no suggestions, with the reason shown. `api/catalog.py` stays only as the facts fallback for servers before #572. The LFM2.5 model-card sampling was measured (`scripts/console/card_sampling_eval.py`: no regression, no gain) and lives in the xllama manifest (xllama #643).

- **Follow-ups of the daemon**: the owner's phone acceptance (#72).

- **Web tools on the console models**: run the `web` cases and `--variant web` (now the default profile when `[web]` is set) on lfm25-8b-a1b and the other console models, and tune from there. Browsers and JavaScript pages stay with MCP (Playwright).

- **Tool retrieval, next steps** (from current practice: Anthropic's tool search recommends "keywords that match how users describe tasks", which is what `keywords.py` does; ToolRet, Toolshed and Tool2Vec show enriched documents and query context help any retriever), cheapest first:
  - accent folding and light stemming (Snowball it/es/fr/de/pt) in `harness/bm25.tokens`, so "cercami", "météo"/"meteo" and German compounds match;
  - the previous user request is already part of the query (`harness/turn.py:retrieval_query`); giving it a lower weight, or adding one more turn, is still open. Keeping recently called tools in the set was measured and ruled out (above);
  - generated example requests per tool and language (offline, by a larger model) instead of hand-kept word lists;
  - hybrid BM25 + a small multilingual embedding model on the client CPU (multilingual-e5-small 118M or EmbeddingGemma-300m), fused by reciprocal rank, if the per-language recall still shows misses. A model-driven `search_tools` meta-tool only as a fallback: every search costs a full generation on the single slot.
- **Semantic tool retrieval**, only if MCP use shows BM25 misses that matter: embeddings from a backend with a separate embedding endpoint. Not on xllama, where embeddings share the single resident session with chat.

## Asks for the xllama server

Open: per-model sampling in `/v1/models` and the manifest (xllama #622, #643; v1.11), and for ADR 0003: Qwen3 thinking on the tool path (#655), a measured n_ctx above 2048 for lfm25-8b-a1b (#649), and per-request reasoning control as a token budget (#648). Delivered: the upstream LFM2 tool-call parser fixes (#610, #625; measured with `scripts/console/lfm2_parser_probes.py`: on lfm25-8b-a1b an undeclared call is returned as made, 6/8, instead of forced onto a declared tool; receipts #644). Delivered and used: `top_k`/`repetition_penalty` with the accepted fields in `/health` `sampling` (#609, used by `api/sampling.py`), the llama.cpp commit and applied patches in `/health` `runtime` (#611); also used when the server reports them: `/health` `version` and capabilities and `/v1/models` `n_ctx`/`kind`/`role`/display name (#572), `reasoning_content` (#574), `usage.completion_tokens_details.reasoning_tokens` (#585), `usage.prompt_tokens_details.cached_tokens` (#595). `api/catalog.py` stays as the fallback for servers before #572.

## Not planned

- Running inference on the PC
- Binary distribution (the Python package covers it)

How it is built: [`ARCHITECTURE.md`](ARCHITECTURE.md). Release notes: [`CHANGELOG.md`](../CHANGELOG.md).

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.21.2] - 2026-12-31

### Fixed

- **A question about the time no longer costs the conversation its other tools.** `get_current_time` is offered only while the request is about the time, and when it left, the whole kept set was dropped with it: in a conversation about the news, "cosa abbiamo chiesto?" was offered `list_dir` and `read_file` alone, without `web_search`. Now only the clock leaves.
- **The first message after `/compact` no longer waits for the whole prompt to be read again.** `/compact` changes the history, and its summary request can take the console's cached prompt. The terminal now has the console read the new prompt while you type, as after `/model`, `/tools` and `/lang`.

## [0.21.1] - 2026-12-31

### Fixed

- **`/compact` no longer summarizes turns that are shorter than a summary.** With only "ciao" and its reply to summarize, lfm25-1.2b-instruct wrote about a "file.txt" and command results that nobody had mentioned, and that text became part of the conversation. Such turns are now kept word for word, with no request to the model, and only the old environment blocks are removed. A summary that comes out no shorter than the turns it replaces is discarded in the same way.

### Changed

- `/compact` in the terminal says that the summary it shows was written by the model and replaces the older turns, or that the messages were kept.

## [0.21.0] - 2026-12-30

### Changed

- On compatible xllama models, chat, agent and evaluation requests reserve part of the fitted reply for an answer or a tool call by sending `reasoning_budget_tokens` (#90).

### Added

- `xlr model ls` and the terminal and web model pickers show use suggestions from the console catalogue. Saved choices keep their precedence.
- **The eval scores what a web search asks for, not only that it searched.** A case can name the terms a free-text argument must carry (`arg_terms`, check `terms`, metric `arg_terms`). On the console lfm25-1.2b-instruct answered "ci sono news dal web?" with `web_search` for "latte ultimo", and the eval passed it because the tool was right. The `it-tools` suite scores its web queries this way and adds two news requests ("ci sono news dal web?", "trovami in rete le ultime notizie sull'Italia"), 88 cases; it is now revision `it-tools.1`, so `--compare` refuses older `it-tools` reports.
- **The eval asks for an opinion on the results just shown.** Two `it-tools` cases ("cosa ne pensi?", "e tu che ne pensi?") follow a web search and its summary in the history. They pass on a reply that draws on those results without a new call, and fail on a refusal or a request to clarify. On the console, lfm25-1.2b-instruct answered such a follow-up with "Non ho informazioni specifiche su di te". The suite has 90 cases and is now `it-tools.2`.

## [0.20.0] - 2026-12-12

### Changed

- **`web_search` on SearXNG asks for the session's reply language.** With `language = "it"` (or `/lang it`), the search sends `language=it`, so "ultime notizie" also finds Italian sources instead of only the instance's default language. Without a reply language nothing changes. Brave is not affected.

### Fixed

- **The console no longer re-reads the whole prompt each time the offered tools change.** With `-t all` and more tools than the model's `max_tools`, retrieval picked a new set for every request, and the tool schemas open the prompt: on lfm25-1.2b-instruct each change cost a full re-prefill, 1000–1150 tokens and 4–5 s before the first word. The last turn's set is now offered again while it covers the request (every tool the request matches is in it, and `get_current_time` only while the request is about the time), and the prompt warm-up offers that same set. Over a five-turn web conversation the set changed on 1 turn instead of 4, and a follow-up such as "e su openai?" keeps `web_search` instead of falling back to the file tools.
- **"The history no longer fits" now comes with the first turn left out.** With tools, the warning compared the history alone with the budget, leaving out the system message and the tool schemas. On lfm25-1.2b-instruct at n_ctx 2048 the schemas take about half of it, so older turns were already being left out several turns before the warning. It now follows the kept context cut, which counts the whole prompt. Plain chat still uses the history estimate.

## [0.19.0] - 2026-12-09

### Added

- **Voice input in the terminal UI** (`voice` extra). Ctrl+G or `/voice` records from the microphone, with the time in the status line. Enter or Ctrl+G stops, the console transcribes the clip, and the text goes into the draft to read before sending; Esc discards it. At most 30 s, kept in memory only, nothing recognized locally. `/voice ID` picks the speech model, and the language follows `/lang`. Without the extra, PortAudio, a microphone, a speech model or the console's `transcriptions` capability, it says why in one line.
- **`xlr transcribe FILE`: speech to text on the console** (`POST /v1/audio/transcriptions`, xllama ADR 0016). It uses the first downloaded model with role `transcription` (`-m` picks another), and takes `--language`, `--prompt` and `--json`. Before uploading, xlr checks what the console accepts: a 16-bit PCM WAV of at most 30 s and 8 MiB. A console without the `transcriptions` capability, or with no speech model downloaded, gets a one-line reason (`xlr model pull whisper-base-cpu-fp32`). A `transcription_timeout` is not retried as busy.

## [0.18.1] - 2026-12-09

### Fixed

- **Speech-to-text and rerank models are no longer offered as chat models.** Bare `/model` listed `whisper-small-dml-fp16` and `rerank-bge-v2-m3`, which could be chosen even though they cannot answer a chat request. Models with catalogue role `transcription` or `rerank` are now kept out of the picker, refused by `/model ID` and `-m` (`… is not a chat model (transcription)`), and never taken as the default. `xlr model ls` still lists them, with their role.

## [0.18.0] - 2026-12-09

### Added

- **Categories and multi-word filtering in the model picker.** Bare `/model` has a category row under the filter: All, On console, To download, Tools, Reasoning and Trained, each with its count. Tab and Shift+Tab switch between them, and a category with no models is hidden. The filter now matches what each row shows (status, abilities, name), so `reasoning` or `gpu` narrows the list. Every picker takes several words, all of which a row must match, and a `!` word excludes (`tools !coder`). Models not downloaded sit under a To download heading, which the arrows skip.

### Changed

- **Fine-tuning samples also teach the reply after a tool's result and abstention with no tools.** In `scripts/train/build_tool_sft.py`, a call target can carry an `answer` whose time and date are read from the `get_current_time` result. Each case runs on its own fixed clock, which the environment block reads too. The training set gains 56 plain-chat cases. The first LoRA trained without either missed the hour or the day after calling the tool, and invented tool output with no tools offered (ROADMAP, Ruled out).

## [0.17.0] - 2026-12-08

### Added

- **Eval suite `it-tools`: tool calls asked in Italian, with and without a greeting first** (80 cases, the v1 checks). This is the held-out half of a fine-tuning set for lfm25-1.2b-instruct. That model stops calling `get_current_time` for "che ore sono?" after a bare "ciao" (`env-agent-4`, 0/10).
- **`scripts/train/build_tool_sft.py` builds tool-calling fine-tuning samples from the harness's own requests.** It runs each training case through the eval with a recording client in place of the console, and writes the request followed by the case's target. The output is the format xllama's `--render-train-samples` reads (xllama #1173). No training prompt is one an eval measures.

### Fixed

- **The LFM language lists follow each model's card.** lfm25-230m and lfm25-8b-a1b list Italian and Portuguese, and lfm25-350m lists Portuguese, so xlr no longer warns that an Italian chat on the 230M or the 8B is outside the model card. The 1.2B models and LFM2 2.6B keep their eight languages.

## [0.16.1] - 2026-12-08

### Changed

- **`xlr model eval` fails a call the agent would refuse, and scores time and date questions on the answer the user reads.** Suite v1 is now revision `v1.2`; `--compare` refuses a `v1.1` baseline.
  - New check `valid` (summary line `valid_calls`): the expected tool with arguments its schema refuses, such as `get_current_time({"additionalProperties": {...}})`, which lfm25-350m sends, no longer passes.
  - New cases `env-agent-4`…`7`: the time and the date asked after a greeting, with every built-in tool offered. The run goes on after the call, and the reply must contain the hour or the day. lfm25-350m had answered "che ore sono?" with an invented `<error>`, and the old cases checked only the first call.

### Fixed

- **A tool call refused for its arguments is shown in the transcript**, as an unknown tool already was. Before, only the model's reply to the error appeared, with no visible cause.

## [0.16.0] - 2026-12-03

### Added

- **An experience ledger records turns that could train the console's model, with the evidence of how they went** (xllama #1110, #202).
  - `xlr train capture [SESSION] [--turn N]` appends a turn of a saved session to a local, append-only `experiences.jsonl` with its evidence: your rating (`--like`, `--dislike`, `--correction TEXT`) or a check command xlr runs in the session's directory (`--check CMD`, exit 0 = verified).
  - A turn is a training candidate only on that evidence. A failed check or a `dislike` leaves it out. The model's own words never count, and neither do the exit codes of the commands it chose to run, which are recorded for context only.
  - `xlr train experiences` lists the ledger.
  - `xlr train send ID…` posts the named candidates as preference samples, and nothing else. Capture makes no network request.
  - The console's in-app training ignores samples sent over the LAN unless its settings opt in (xllama #929).

- **`xlr train status` shows what the last on-device run trained on** (xllama #1107). A console that sends `result.dataset` gets one more line: the first 12 hex digits of the SHA-256 of the samples the run read, how many it read and used, its tokens, and how many it skipped as dislike, as not rated on the pad, as duplicates and for holding a control token (such as a typed `<|im_end|>`). An older console, or a block with a missing or mistyped field, shows nothing more; `--json` is the server's body as before.

## [0.15.0] - 2026-12-02

### Added

- **A LoRA adapter trained model is shown as one** (xllama #1076). The console can now hold a trained model that is a LoRA adapter applied at load to its catalogue base, and reports it as `"adapter": true` in the `trained` object of `/v1/models`. `xlr model ls` names it `LoRA on <base>` instead of `base <base>`, and `xlr model show` adds `weights: LoRA adapter applied to <base> at load`. Each in-app training run now publishes its own id; `xlr train status` already shows the one the last run published.

## [0.14.0] - 2026-12-02

### Added

- **`scripts/bench_turnlog.py` measures the daemon's turn event log** (#179). A turn keeps every event it streamed until the next turn, so a late or reconnecting client can replay it; nothing capped that list. Measured on CPython 3.12 (one event per streamed token, token-sized text): about 250 bytes per event, 2.4 MiB at 10 000 tokens, 24 MiB at 100 000 and 239 MiB at 1 000 000; a full replay of 100 000 events serializes 5.5 MiB in 0.2 s. A turn is bounded by its steps (8 by default, at most 50) times one reply each, and a reply by the model's context (4096 tokens at most for xllama's chat models): about 205 000 tokens and 49 MiB in the worst case, about 1 MiB with the defaults. No cap is added; the figures and the bound are in `daemon/turnlog.py`.
- **Each release gets its GitHub Release.** After PyPI publishes a tag, the release workflow creates the GitHub Release with the version's CHANGELOG section as its notes and the wheel and sdist attached (`scripts/release_notes.py`). v0.12.0 to v0.13.1 had been published to PyPI without one.

### Changed

- **The README, package description and SECURITY match 0.13** (#177). The command table lists `xlr config tools`. "Use with other tools" says that a second request straight to the console gets `503 busy`, that `xlr` retries for `--wait` seconds, and that through the daemon a new turn waits for the console for up to `[daemon] queue_wait_s` (300 s; `0` keeps the immediate 503). The package description names the agent harness, the local daemon and the web client instead of "Thin remote CLI". SECURITY says what the daemon does with a WebSocket: closed with `1008` before it is accepted when the checks fail, and closed anyway when they pass (no route serves WebSockets; a test now covers that case). The `xlr --help` screenshot and its asciinema source are re-recorded from 0.13.1 (the epilog's shell-completion hint was missing), and the alt text names that version.
- **CI measures the `xlr` processes the tests start and fails under the measured coverage** (#176). The daemon and CLI code that the e2e and daemon tests run in real subprocesses was not counted (`daemon/server.py` 64%, `cli/daemon.py` 67%, `__main__.py` 0%). Coverage's subprocess patch (`[tool.coverage.run] patch = ["subprocess"]`) now measures them (98%, 93%, 100%), and the total rose from 92% to 93.36% on Python 3.11, 3.12 and 3.13. The test job fails under 93% (`--cov-fail-under=93`).

### Fixed

- **Attached clients are told when `run_shell` runs without a sandbox** (#170). With `[agent] sandbox = "auto"`, a missing or failing bubblewrap printed a one-time note only on the process stderr. When the shell ran inside the daemon, the TUI, `xlr run` and the web client never saw it. The same wording is now a turn `warning` in the event stream, so every client path shows it; the daemon process still prints it once. The daemon's session state (`GET /v1/sessions/{id}/state`) has a `shell` field (`confined`, the probe's `reason` when not, `refused` for `sandbox = "bwrap"` without one; null when the tools have no `run_shell`), and the terminal header and status line (`shell unconfined` or `shell refused`) and the web client (a note above the messages) show it before any command is approved.
- **xlr works on Windows, and CI runs the suite on Windows and macOS** (#175). The tests had run on Ubuntu only; a Windows job found these, now fixed:
  - every session check after a write said "changed on disk": the revision was taken from the writing handle (`os.fstat`), which on Windows disagrees with the path's `stat` until the handle closes. It is now read by path, under the store lock, once the file is closed;
  - `xlr run` piped or with `-o json` raised `UnicodeEncodeError`: a Windows pipe gets the ANSI code page, which holds neither xlr's marks (`●`, `⎿`) nor most replies. xlr writes stdout and stderr as UTF-8 on every OS;
  - tool lines and approval prompts showed absolute paths: `short_paths` knew only `/`; it now uses the OS's separators and roots;
  - the full-screen chat was laid out one column narrower than its window where Rich saw a legacy Windows console; its layout consoles are never one;
  - Ctrl+Break or closing the console window (`SIGBREAK`) ended `xlr daemon start` without removing its state file; it is now handled like `SIGTERM` and `SIGHUP`.
  macOS needed no product change. The CI jobs do not set `XLR_REQUIRE_SANDBOX` (bubblewrap is Linux-only, and the sandbox tests skip on `sandbox.probe()`); the shell-completion answers for bash, zsh, fish and PowerShell are tested on all three systems.
- **Plain chat gets only the environment facts it can use.** With no tools (`-t none`, the evals' chat cases), the `<environment_context>` block still carried the folder and `<git_repo>no</git_repo>`. lfm25-350m answered "what files are here?" with the folder's path and read "no" as a file or repository name (suite v1, Series S: abstain-en-1, abstain-it-9, abstain-multi-it). The plain-chat block now has the date, time zone and OS only, in either placement; the agent path keeps the folder, and its git fact is a sentence (`<git>cwd is inside a git repository</git>`) instead of a bare yes/no. The block is still built once per turn and stored with it.
- **The eval suite scores what its cases mean (suite v1.1).** Read from the Series S runs of 2026-12-02 (lfm25-350m, lfm25-1.2b-instruct): `{hour}` and `{day}` failed replies in the environment block's own ISO 8601 format (`2026-12-02T12:12+01:00`) and now read ISO datetimes and dates, in local time; "is not available" / "non è disponibile" and "real-time access" count as saying it cannot, a value such as "size: not available" does not; a blank reply no longer passes a case that expects no call; the `retrieval` cases whose tool needs a parameter the prompt cannot give (Slack channel id, GitHub owner and repository, email subject: retrieval-2, -3, -6, -7, -12, -13) also pass when the reply asks for it (new check `asks`, metric `asks_for_param`); "search the files" / "cerca nei file" accept `grep`; `missing_param` is scored on the step after the tool error, with `first_step_ok` keeping the first step visible. Reports carry `suite_version` (`v1.1`), and `--compare` refuses a baseline of another version (earlier reports read as `v1`) before running.
- **`get_current_time` is offered only when the request is about the time.** It was in every tool profile and repeats what the environment block already gives every turn (`<current_date>`, `<timezone>`), and small models called it for greetings: in suite v1 on Series S (2026-12-02), 13 of lfm25-350m's rows and 5 of lfm25-1.2b-instruct's with the block in the system message (14 and 12 with it as a user message) were `get_current_time` calls to "ciao", "ok", "grazie", "buongiorno" or "hello, how are you?". A tool can now be on demand (`Tool.on_demand`): tool retrieval offers it only to a request whose words match it (a BM25 score above 0, from its name, description and its words in it/es/fr/de/pt), even when the profile fits the model's `max_tools`. "che ore sono?", "what time is it?", "what's today's date?" and "wie spät ist es?" still get it. Offline, over the v1 cases that do not expect it, the clock is now offered to 3 of 119 instead of 98 (with the function-word change below), each with a time word ("che ore sono a Tokyo…" and "what time is it in Tokyo…" for `convert_time`, "minutes in a day"), and retrieval recall is unchanged. The cost: a turn about the time, and the one after it, adds the tool at the end of the list, so the console re-reads the prompt from there.
- **Tool retrieval ignores function words and reads a URL as a URL.** BM25 matched "the", "a" and the pieces of a URL, words that say nothing about the tool: "download the page https://example.com" (suite v1, retrieval-9) offered Slack, the browser and the calendar and not `fetch`, on both models and in all four runs, and any English request with "the" matched the on-demand `get_current_time` ("what is the capital of France?"). The scorer now drops the articles, prepositions, pronouns, conjunctions, auxiliaries and question words of English, Italian, Spanish, French, German and Portuguese (the languages of the built-in tools' retrieval words, none of which is dropped), and a URL is the one term `url`; web page passages are ranked the same way. A request that matches no tool beyond `list_dir` and `read_file` now gets those two alone, instead of the next tools in profile order. Offline over suite v1 (`max_tools` 6), retrieval recall stays 87/93: retrieval-9 and retrieval-21 (French, with a URL) now get `fetch` and `browser_navigate`, and the Italian "che tempo fa domani a Roma?" (retrieval-0, and its follow-up retrieval-23) loses `get_forecast`, which it had matched only through the Italian "a" against the English article in "for a location".
- **Built-in tools refuse arguments they do not take.** Their schemas now say `additionalProperties: false`, so a server that builds its grammar from the schema cannot produce such an argument, and `Tool.validate` refuses one even for a tool with no parameters: lfm25-350m called `get_current_time` with `{location, time}` and `{source_timezone, time}` and the call was accepted. MCP schemas are kept as the server gives them.
- **The system prompt no longer steers away from web and MCP tools.** "Use tools only when the request needs files or commands" became "… needs a tool's result"; chit-chat still gets a plain answer.
- **The tests no longer depend on your terminal settings.** With `FORCE_COLOR=0` (rich forces colour for any non-empty value) six rendering tests failed, and with `NO_COLOR=1 TERM=dumb` two did. An autouse fixture in `tests/conftest.py` now clears the colour and terminal variables rich, prompt_toolkit and xlr read and pins `COLUMNS`/`LINES`, so every test starts from the same settings; a test that needs one sets it itself (#172).
- **An unusable runtime directory is explained.** Where platformdirs finds no runtime directory it can use (no `/run/user/<uid>` and an unsafe temporary fallback, as in some containers and `su` shells), `xlr daemon start` printed a `PermissionError` traceback. It now fails with one line that says to set `XDG_RUNTIME_DIR` to a directory only you can use, and the commands that only look for a running daemon (`xlr`, `xlr run`, `xlr daemon status`) treat it as no daemon instead of crashing (#173).

### Security

- **`allow_shell` needs the sandbox.** With `sandbox = "auto"` (the default) and no OS sandbox (bubblewrap missing or unable to create one), a command matching `allow_shell` ran without asking and unconfined, with only a one-time notice. Such a config is now refused when it loads, with a message naming `allow_shell` and the sandbox, and `xlr doctor` fails its sandbox check; make bubblewrap work, remove `allow_shell`, or set `sandbox = "off"` to run those commands unconfined on purpose. `sandbox = "bwrap"` still refuses to run commands without a sandbox (#171).
- **A rotated daemon token takes effect without a restart.** `xlr daemon token --rotate` replaced the token file, but a running daemon kept accepting the old token until it was restarted, so a rotation after a leak did nothing until then. The daemon now checks the token file on each request (one `lstat`) and reads it again when it changed: the old token gets `401` from the next request and the new one is accepted. A token file that can no longer be used (removed, open to other users, not valid) accepts no token until it is fixed, and the daemon logs why, never the token. `--rotate` now says the running daemon refuses the old token from its next request (#178).
- **`write_file` and `edit_file` write atomically, only where they checked.** They wrote with `Path.write_text` after the permission check, so an interruption could leave a truncated file, and a symlink swapped in after the check was followed. They now use `api/atomic.replace_file`: the new contents go to a temporary file in the same folder, flushed and renamed over the target, so the file holds the old contents or the new ones in full; an existing file keeps its permission bits (a new one gets the usual 0o666 less the umask). The path is resolved again before the temporary file is made and before the rename, and a path that leads elsewhere now (outside the working folder, or to a protected entry) is refused with nothing written. A file with several hard links is replaced, not written through (#174).

## [0.13.1] - 2026-12-02

Since v0.13.0, tagged `v0.13.1`: `xlr model show` prints the environment placement.

### Fixed

- **`xlr model show` prints where the environment block goes** (`environment: system  [xllama]`), as `--json` already did (#169).

## [0.13.0] - 2026-12-02

Since v0.12.2, tagged `v0.13.0`: where each turn's environment block goes is chosen per model (`[models."<id>"] environment`), and lfm25-350m gets it in the system message, measured on Series S (#169).

### Changed

- **Where the environment block goes is chosen per model, and lfm25-350m gets it in the system message.** Each turn's `<environment_context>` (folder, date, time zone, OS) went to every model as a user message just before the turn. lfm25-350m read it as part of the request: to a plain "ciao" it looked for a file named `environment_context.txt` and listed the folder before answering. The placement is now a property of the model's profile (`[models."<id>"] environment = "user" | "system" | "off"`, or the catalogue entry an eval chose), and the `base` eval variant runs each model's own choice. Measured on Series S (suite v1, xllama 1.12.0.3509): lfm25-350m 215/320 with the block in the system message against 181/320 as a user message, abstention 24/42 against 6/42, empty replies 2 against 30; lfm25-1.2b-instruct showed no gain (118 against 119/160) and keeps the default. The cost of `system`: the system message changes every minute, so the console re-reads the prompt each turn.

## [0.12.2] - 2026-12-02

Since v0.12.1, tagged `v0.12.2`: /model shows the speed and memory the console measured, the file format, the size, and the recommended model (xllama #1064; #167).

### Added

- **/model shows what the console measured and what it recommends** (xllama #1064). The details of a model now say its speed and memory on the console as the catalogue measured them (`Series S: 98.3 tok/s decode · 371.6 tok/s prefill · peak 311 MiB`), its file format (`GGUF (llama.cpp)` or `ONNX (ONNX Runtime GenAI)`, which tells whether it can call tools) and its size, for downloaded models too, not only for the ones to download. The catalogue's recommended chat model says `recommended` in the list and `[recommended]` in its label. A console without these fields shows the picker as before.

## [0.12.1] - 2026-12-02

Since v0.12.0, tagged `v0.12.1`: a model the console says cannot call tools runs without them instead of failing the first message (#165).

### Fixed

- **A model the console says cannot call tools no longer fails the first message.** With a tool profile on and a model whose `/v1/models` entry reports `capabilities.tools: false` (for example an ONNX model on xllama, whose chat template renders no tools), xlr sent the tools anyway and the console refused the request ("tools require a GGUF chat template"). The backend's own answer now decides: the turn offers no tools, a note says replies come without tools and that `/model` switches to a model that can, the `/model` picker marks such models `no tools`, and the header reads `tools: off for this model` (also when attached to the daemon, whose session state now carries `model_calls_tools`). A `[models."<id>"] tools = true` override still wins, and a model of unknown ability keeps its tools as before.

## [0.12.0] - 2026-12-02

Since v0.11.3, tagged `v0.12.0`: models trained on the console say so and what they were trained from (xllama #1072; #163), a new daemon turn waits for the console instead of getting 503 (#159), the README installs from PyPI (#160), and the built package is tested as installed before it is published (#161).

### Added

- **Shell completion is documented** (xlr --install-completion / --show-completion), and the --help footer points to it.
- **«Use with other tools»** in the README: pointing an OpenAI-compatible tool at the console, with its limits.
- The README shows the terminal UI in a conversation (docs/media/xlr-tui-conversation.gif).
- **Models trained on the console say so, and what they were trained from** (xllama #1072). xlr reads the new `origin` and `trained` fields of /v1/models when present: `xlr model ls`, the /model picker and the web client mark a trained model with its base, `xlr model show` prints its origin, base, method, date and samples (also in `--json`), its context and languages fall back to the base's catalogue entry where the console reports none, and `xlr model pull` of a trained id says it cannot be pulled. `xlr train status` names the published model. Older consoles omit the fields and nothing changes.
- **The built package is tested as installed.** CI and the release job install the wheel in a clean virtual environment, with and without extras, and run xlr --version, --help and doctor (against the test fake, and against a closed port, where it must fail) before anything reaches PyPI.

### Changed

- **PyPI first.** The README installs from PyPI (uv tool, pipx, uvx); git installs move under «From git».
- **A new daemon turn waits for the console instead of getting 503.** While another session uses the console, a new turn queues (up to 4 waiting, at most [daemon] queue_wait_s, default 300 s), shows how many requests are ahead in the terminal UI and the web client, and can be cancelled while it waits. 503 busy now means the queue is full; queue_wait_s = 0 restores the old behaviour.

## [0.11.3] - 2026-12-01

Since v0.11.2, tagged `v0.11.3`: the README renders on PyPI with its images and the project banner (#158).

### Changed

- **README images use absolute URLs.** The `docs/media/` images point at `raw.githubusercontent.com`, so they also show on the PyPI project page. The README opens with the project banner (`docs/media/social-xllama-remote.png`).
- **More project links on PyPI.** `[project.urls]` adds Source, Changelog and Releases next to Homepage, Documentation and Issues.

## [0.11.2] - 2026-12-01

Since v0.11.1, tagged `v0.11.2`: the repository is ready to be public and the package can be uploaded to PyPI (#155, #156).

### Added

- **Releases go to PyPI from a tag.** `.github/workflows/release.yml` runs only when a `v*` tag is pushed: it checks that the tag matches the package version, builds the package and publishes it through PyPI trusted publishing (no stored token), behind the `pypi` environment.
- **`NOTICE`** lists the dependencies and the extras with their licenses. It ships in the wheel and the sdist with `LICENSE` (`license-files`).

### Changed

- **PyPI upload is allowed.** The `Private :: Do Not Upload` classifier is gone (#156). The superseded `License ::` classifier is gone too; `license = "MIT"` stays, and the build needs `hatchling>=1.27`.
- **Docs for a public repository.** New README (install from PyPI or git, the trusted-LAN warning, the disclaimer), security reports through GitHub private vulnerability reporting, generic notes for the console scripts, and no private-repository wording left.
- **Tests use documentation addresses** (RFC 5737) where they named a LAN address. Same assertions.

## [0.11.1] - 2026-12-01

Since v0.11.0, tagged `v0.11.1`: `xlr train status` shows the samples by origin and whether LAN samples train (xllama #929; #153).

### Added

- **`xlr train status` says whether your ratings train the model.** Since xllama #929 (PR #974; packages after v1.12.0), samples sent with `xlr train prefs` are stored but train the console's model only when the owner turns on "Also train on samples sent over the LAN API" in the console's Settings, and `usable samples` counts what the next run would take. The status now shows the samples by origin (console pad, LAN API), says when LAN samples are not used and where to turn them on, and shows the last run's outcome as the console reported it. Consoles before #929 show neither line.

## [0.11.0] - 2026-12-01

Since v0.10.0, tagged `v0.11.0`: models to download come from the console's `/api/catalog`, and the model picker says more (#151).

### Changed

- **Models to download come from the console.** The picker's "not downloaded" rows, the `/model ID` hint and `xlr model pull`'s id check now read the console's own catalogue (`GET /api/catalog`, xllama ≥ 1.11) instead of the copy kept in xlr, which could list models the console no longer offers and missed new ones. A row shows `cannot download now` when the console would refuse the pull, and the details give the download size. A console without `/api/catalog` gets no suggestions, and a note says why (xllama's contract).
- **The picker says more.** A column shows what the backend says each model can do (`tools`, `reasoning`), a downloaded model xllama has no catalogue entry for reads `not in the catalogue` instead of a blank, and the details say where each sampling value comes from (model card, server default, your config).

## [0.10.0] - 2026-12-01

Since v0.9.0, tagged `v0.10.0`: a system prompt that names the model and keeps xlr as where it runs, measured with the new persona eval suite (#149); a test that waited a fixed 50 ms for an asynchronous load now waits for the load (#146, #148).

### Changed

- **The model knows what it is.** The system prompt no longer says "You are xlr, a helpful assistant": the model is "an AI model running in xlr", and a line names it from its profile (the server's `display`, else the catalogue, models.dev or a `[models."<id>"] display` override, else its id), with leave to say it does not know anything else about itself; one sentence asks for short answers. The old wording made gemma4-e2b answer "I am xlr, a helpful assistant" (and "Mi chiamo xlr" next to "trained by Google"), and models without a name made one up: lfm25-8b-a1b said it was made by OpenAI, Google, "Infinisec". Measured with the new `persona` eval suite (24 cases: identity, register, brevity) and v1, both models, one console package each:
  - identity: gemma4-e2b 6/8 → 8/8 correct (it says "Gemma 4"); lfm25-8b-a1b invents its maker in 1/8 replies instead of 5/8 and names itself in 3/8 (persona suite 75% → 88% and 58% → 67%);
  - v1 (tool use): gemma4-e2b 128 → 127/160, lfm25-8b-a1b 132 → 135/160, within noise. To watch with `--repeat`: on gemma4-e2b three multi-turn cases asked instead of calling the tool, and two Italian refusals came in English.
  - Two wordings were measured and dropped: "the AI model behind xlr" made lfm25-8b-a1b say "developed by xlr"; "address the user informally (tu, du, tú)" made gemma4-e2b write "du" in Italian (it already said "tu" without it).
  - Known gap: xllama's `display` carries the package ("LFM2.5 8B-A1B MoE (GGUF · CPU · 3.57 GB, experimental)"), and the model repeats it. A bare name and maker are requested in xllama #961; until then xlr does not trim it.

### Fixed

- **Eval scoring.** A refusal saying "I do not have access" now counts as one (only "don't have" did). Reply-language detection leaves very short replies undetermined instead of mislabelling them ("I am Gemma 4." read as Latin): Lingua's minimum relative distance is 0.1, which on the console replies kept every Italian and Portuguese label and dropped every wrong one. Both change `abstention` and `language_match` in v1 reports compared with ones saved earlier.

## [0.9.0] - 2026-11-30

Since v0.8.1, tagged `v0.9.0`: pickers that use the fullscreen chat's screen and the mouse (#143), docs matched to xllama's LAN API (#142).

### Changed

- **Pickers use the screen they have.** In the fullscreen chat, `/model`, `/sessions`, `/tools` and the folder-trust question now fill the screen's free rows, with the key hints on its last row (they stopped at 20 rows, leaving the rest blank). Standalone (`xlr model use`, the model choice at start, `--plain-repl`) they still open below the prompt at most 20 rows tall and are erased when done. Either way the list scrolls from its real height, keeping two rows of context around the selection.

### Fixed

- **The mouse works in pickers.** The fullscreen chat captures the mouse, but the lists ignored it: the wheel now moves the selection, a click selects a row and a click on the selected row picks it.
- **The docs match xllama's LAN API again.** ARCHITECTURE no longer says xllama lacks `/api/chat` (served since xllama 1.11) or that `/health` has no version field (it reports `version` and `api`); the README says which routes have a command instead of claiming every one.

## [0.8.1] - 2026-11-30

Since v0.8.0, tagged `v0.8.1`: `xlr train status` reports the retention gate of xllama #896 (#140).

### Added

- **`xlr train status` says why the last job failed.** When the state is `fail`, the server's `result.error` is printed; a model refused by the retention gate (xllama #896) reads `error: retention: …`. When the gate ran, its readings are shown too: `retention loss (nats/token): base … · trained …` (both 0, not shown, when it did not run). `--json` is unchanged.

## [0.8.0] - 2026-11-30

Since v0.7.0, tagged `v0.8.0`: faster long chats on a small context (#138).

### Changed

- **Long chats on a small context stay fast.** When the history no longer fits, the environment blocks of past turns now go first (the current turn's block supersedes them), before any question or answer. On gemma4-e2b (n_ctx 2048, console 1.12.0.2948) five short turns had filled the context, 456 of ~730 history tokens being those blocks; from then on every turn dropped its oldest exchange and re-read the whole history. Replaying that session (`scripts/bench_context_cache.py --chat`, 15 turns): 67% of the prompt from the console's cache instead of 42%, 4.2 s per turn instead of 18.4 s (median).

## [0.7.0] - 2026-11-30

Since v0.6.0, tagged `v0.7.0`: a code review in six steps (#131–#136): security and correctness fixes, one plain-chat path, a clearer organization, stricter tests and CI.

### Fixed
- **Daemon: every error is JSON in the API's shape**, as documented: an unknown route (404 `not_found`), a wrong method (405 `method_not_allowed`) and a bug in a handler (500 `internal_error`, the traceback in the daemon's log) were Starlette's plain text.
- **Web client: a stream that keeps closing without events stops reconnecting** after 5 tries and says it lost the connection; a clean close used to reset the count, so it could reconnect every half second forever.
- **Docs:** the eval suite has 160 cases (README said 126); `POST /v1/sessions` also takes `mode` (ARCHITECTURE).
- **Output is never cut into lines by xlr itself.** In a pipe Rich wrapped every printed line at 80 columns, so a long path (`xlr daemon token`), an id or a log line reached a script in pieces; the terminal now does the wrapping.

- **`xlr run -t none` takes the same path as the REPL's plain chat.** It had its own copy, which saved the reasoning of a model that writes it inline as part of the answer (without streaming), and saved the question of a reply cut off mid-stream; now the reasoning is left out and a reply that ends early saves nothing, as in the REPL. The request always streams; `--stream/--no-stream` (and a terminal or not) decide only whether the answer is printed as it arrives or once at the end.
- **Daemon: a clear or a compaction no longer runs while an update rewrites the session** (it answers `session_busy`), and the terminal client attached to the daemon keeps the daemon's context and reply budget instead of overwriting them with its own model profile.

- **`deny` patterns reach the files `grep` and `list_dir` walk.** They applied only to the path a tool was given, so `deny = ["secrets/*"]` did not stop `grep path=.` from returning lines of `secrets/key.pem`; a denied entry is now withheld from `list_dir` too.
- **`allow_shell` can no longer be steered outside the working folder.** The path check looked for `/` or `~` only at the start of a word, so `cat "/etc/passwd"`, `cat \/etc/passwd`, `git diff --output=/tmp/x` or `grep -f/etc/passwd` matched `cat *`/`git *`/`grep *` and ran without asking. Words are now split as the shell does, and an absolute or home path (also after `=` or a short option), `..` or a variable sends the command to the user.
- **A `pre_tool` hook that times out blocks the call**, as one that cannot start does; it used to let the call through with a warning.
- **The stable context cut never stubs results the model has not read** (the latest calls' outputs), does not grow from a turn that is cancelled or fails, starts afresh after a model switch, and is not changed by the prompt warm-up.
- **`grep` stops on a cancel** between files instead of finishing its walk.
- **`/compact` uses the model's sampling** for the summary request, as turns do.
- **Fullscreen chat: two scroll keys pressed together scroll from where the first left the view.** Scrolling started from the position of the last paint, so Home followed at once by Ctrl+↓ jumped back to the end.

### Changed

- **Tests and CI:** shared fakes and helpers live in `tests/support/` (no test module imports another); UI and idle-close tests wait on conditions or a test clock (`Service.clock`) instead of fixed sleeps; every test has a 120 s timeout (`pytest-timeout`); CI runs the suite in parallel (`pytest-xdist`, 919 tests in about 1.5 min instead of 5) with coverage (92%), checks `app.js` with `node --check` and builds the package. Ruff also checks `SIM`, `ASYNC`, `PERF` and `RUF`; no `type: ignore` or `noqa` is left in the code: each was replaced by a typed check.
- **Code organization (no change in behaviour):** `cli/run.py` split into `cli/run.py`, `cli/repl_launch.py` and `cli/sessions.py`; a turn's result types moved to `harness/agent_types.py`; the daemon's turn log to `daemon/turnlog.py`; one atomic file write (`api/atomic.py`) for the config, the draft history (no more shared `.tmp` name between two chats) and the models.dev cache (no longer written in place); unused code removed (`XllamaClient.chat`/`iter_chat`, `ChatResult`, the SSE helpers only tests used, `config.save_file`/`resolve_base_url`, `EXIT_OK`, `PROTOCOLS`).
- **Model lists keep the status in a column.** The `/model` picker, the `--plain-repl` list and `xlr model ls` show the id, then the status (`chat`, `default`, `loaded`, `not downloaded`, or a non-chat role), then the backend's name. The marks used to follow the name, so a long name pushed `[this chat]` and `[default]` off the right edge of the picker.

## [0.6.0] - 2026-11-30

Since v0.5.0, tagged `v0.6.0`: context management measured on the console (#129).

### Changed

- **The context cut is stable once a history overflows**, so the console's prompt cache keeps its prefix: what was cut stays cut, and tool outputs are stubbed down to 60% of the budget (all but the newest) when more must go; conversation turns are still dropped only as far as needed. Measured with `scripts/bench_context_cache.py` on gemma4-e2b (n_ctx 2048): 69% of the prompt reused instead of 42%, 7.8 s per request instead of 20.3 s (median). The earlier ladder runs as the eval variant `ctx-minimal`.

### Added

- **`/status` shows the history's estimated size by part**: system, conversation, tool calls, tool outputs, environment.
- **The `recall` eval suite** (`xlr model eval MODEL --suite recall`): a fact said early in a conversation longer than the context window, with the `compact` variant for automatic summaries. On gemma4-e2b automatic summaries kept the fact in 1 of 8 cases (the ladder alone: 0) at 20 times the time, so `/compact` stays a command.
- **`scripts/bench_context_cache.py`**: prompt-cache reuse and time per request of the context cut on a run that overflows.

## [0.5.0] - 2026-11-30

Since v0.4.0, tagged `v0.5.0`: completing the fullscreen chat (#122–#127).

### Added

- **`/sessions` and `/new` in the chat.** `/sessions` opens a picker of saved sessions (a list with `--plain-repl`): Enter reopens one in place of this chat, Del twice deletes one (never the open one). `/sessions ID` or an ID prefix opens it directly; `/new` starts a new session with the same tools and folder. Works in this process and through the daemon.
- **Fullscreen chat: Ctrl+F finds text in the conversation** (Enter/↑ older match, ↓ newer, Esc back to the editor); **Home**, **Ctrl+↑/↓** scroll to the start and line by line; the idle status line shows **context and cache reuse** (`ctx 1.2k/8k · cache 75%`).
- **`/copy [N]`** copies the last answer (or the Nth last) to the clipboard through the terminal (OSC 52, also over SSH), in both terminal editors.
- **Ctrl+X Ctrl+E** edits the draft in `$VISUAL`/`$EDITOR`, in both terminal editors.
- **Sent drafts are kept across runs** for ↑ and Ctrl+R: the last 1000, in the user state folder, mode 0600; not with `--no-save`.
- **Fullscreen chat: Ctrl+O shows a tool's whole output.** The transcript shows a result's first 4 lines; the viewer shows all of it for the latest call, ←/→ for the others (the last 50 are kept), with the call line as its title.
- **Fullscreen chat: a resumed session shows its tool activity** (calls and results between the questions and answers, environment blocks hidden), and its outputs are behind Ctrl+O too.
- **Fullscreen chat: code blocks are highlighted** by their fence's language, in the terminal's ANSI palette; prose keeps only bold, italic and the like, and `NO_COLOR` shows no colour.

### Fixed

- **Fullscreen chat: errors no longer garble the screen.** A traceback was written over the chat by Python's fallback logger and lost on exit, and a bug in a key handler or a paint stopped the chat behind a "Press ENTER" prompt. While the chat runs, records go to a rotating log file (`~/.local/state/xlr/log/xlr.log` on Linux); the error is named in the conversation with that path, and the chat keeps running.
- **Fullscreen chat: a change of model, tools, language, thinking or history stays in the conversation.** It was written only in the command panel that the next Enter closes, so after `/model` the conversation still showed the previous model's notes. The header is also updated as soon as the change is made, not at the end of the command.
- **Fullscreen chat: warnings are yellow and labelled `Warning`** (retries, empty or cut-off replies, a default that was not saved) instead of plain `System` lines.
- **Fullscreen chat: Esc answers at once** in an approval, a picker or the result panel (within 0.15 s), instead of after a wait of up to a second and a half for an escape sequence or an Alt key.
- **Fullscreen chat: a second approval waits for the first** instead of being denied without being shown.

### Changed

- **The model picker is easier to read.** Rows are ordered this chat's model, the saved default (now marked `[default]`, also in the `--plain-repl` list), the loaded model, the other downloaded ones A–Z, then models not downloaded. Each row shows the backend's name (format and size on xllama) in a column after the id. The details pane lists languages and sampling as well, uses up to 8 rows, and explains `[this chat]` next to another model's `[active on backend]`: "Loads on the next reply (… is loaded now)".
- **Fullscreen chat: long conversations stay responsive.** After a resize, a clear or a resume the transcript lays out only its newest rows, and older ones when you scroll, press Home or search; a streaming reply lays out each finished line once. Measured with `scripts/bench_transcript.py`: 200 exchanges resize in 29 ms instead of 601 ms and resume in 0.14 s instead of 1.0 s (2 000 exchanges: 0.15 s instead of 11 s); a 20 000-token reply costs 0.2 ms per frame instead of 26–46 ms. The first Ctrl+F step lays out the whole conversation once.

## [0.4.0] - 2026-11-30

Since v0.3.2, tagged `v0.4.0`.

### Added

- **The model chosen with `/model` is the default at the next start.** A switch in the REPL, the fullscreen chat or the picker is saved in the active profile (`[profiles.<name>] model`), else as a top-level `model` beside `base_url` (now read when no profile is selected), with a note `default model for profile xbox: gemma4-e2b`. `-m` and `XLR_MODEL` stay one-run choices; a URL from `--base-url` or `XLR_BASE_URL` has no profile to save in, so there `/model` changes the session only. The web client's switch changes the session only: a phone on the LAN does not rewrite the laptop's config.
- **`xlr model use [ID]`** shows or sets the default model from the command line, with the `/model` checks (case-insensitive match, non-chat and missing ids refused with suggestions); `--unset` clears it. `xlr model ls` marks the default.

### Changed

- **A saved default model that is gone no longer stops xlr.** Like a resumed session's model, a default deleted or renamed on the backend falls back to the backend's default with a note. A refused `-m` or `XLR_MODEL` is still an error.

## [0.3.2] - 2026-11-30

Fixes since v0.3.1, tagged `v0.3.2`; no new features.

### Fixed

- **An empty answer is reported.** When a reply has neither text nor a tool call and was not cut off at `max_tokens`, the agent warns `no answer: the model returned an empty reply (finish_reason …, N completion tokens)` instead of ending the turn in silence. The fullscreen chat had shown an empty "Assistant" block after a tool result on gemma4-e2b. The REPL, the web client and `xlr run` all show the same warning.
- **`list_dir` in a home workspace reports dotfiles as hidden.** `/home/me` listed `61 protected entries withheld`: every dotfile there is off-limits, and each was counted as protected. Without `all=true` they are now `55 hidden entries not shown (all=true to include)`, and only secret stores (`.ssh`, `.gnupg`…) are counted as protected, as in any other folder. With `all=true` nothing changes: no off-limits name is shown.

### Changed

- **Dependencies:** `uv.lock` moves to httpx 0.29.0 and typer 0.29.3 (#110).

## [0.3.1] - 2026-11-29

Fixes since v0.3.0, tagged `v0.3.1`; no new features.

### Fixed

- **Daemon (#107):** it keeps the last turn of at most 64 closed sessions for late subscribers, the most recent ones, instead of one for every session it ever opened. `xlr daemon stop` waits one timeout (10 s) for all turns that ignore their cancel, instead of 10 s for each.
- **Fullscreen chat (#108):** an unexpected error in a turn shows its type (`KeyError: 'model'`, not a bare `'model'`) and is logged with its traceback.
- **Daemon (#102):** a `PATCH /v1/sessions/{id}` refused as `session_busy` or `turn_running` gives back the controller lease it took, instead of keeping other clients out (`controller_attached`) for the reconnect grace. `GET /v1/sessions` reads the session files off the event loop, so a large session folder no longer stalls the event streams.
- **A `/health` that failed is read again after 30 s** (#103) instead of being kept as "nothing reported" for the life of the client. In the daemon, which keeps one client, a single timeout at the first request had turned off streamed replies, the server's sampling fields and the per-model sampling until it restarted. Concurrent first requests share one read.
- **The web client says when a chat reply hit `max_tokens`** (#104) and may be cut off, as the CLI and the REPL do. An agent turn's own warning (cut off, invalid reply) is no longer followed by a second, generic note.
- **`read_file` and `grep` read a file a line at a time** (#98): a huge file or a one-line dump in the working folder can no longer use up the memory of xlr or the daemon (20 MiB had peaked at 42–212 MB). At most 2000 characters of a line are kept, and a longer line is marked `[line cut at 2000 characters]`. `edit_file` on a binary file says it edits text only.
- **`run_shell` and hooks leave no process behind, and stop on a cancel** (#100). A command runs in a process group of its own, killed when it is done, when it times out and when the turn is cancelled (within 0.25 s, instead of up to the 60 s timeout). Before, a timeout killed only the shell: `npm run dev &` kept running, and a command that only started a background job was reported as timed out. The same as the bubblewrap sandbox already did with `--die-with-parent`.

### Changed

- **CI runs the bubblewrap sandbox and web-client tests instead of skipping them.** The test job installs bubblewrap (and lets it create user namespaces under Ubuntu's AppArmor policy) and node, pinned with `actions/setup-node`; with `XLR_REQUIRE_SANDBOX=1` and `XLR_REQUIRE_NODE=1` a missing tool fails the test. Dependabot updates `uv.lock` (the `uv` ecosystem), and ruff bans relative imports (`TID`) (#106).

## [0.3.0] - 2026-11-29

Everything since v0.2.0, tagged `v0.3.0`. Entries describe the behaviour at release; intermediate steps are in the git history.

### Added

- **The turn protocol of [ADR 0003](docs/adr/0003-agent-turn-protocol-and-context-budget.md) (points 1–8), behind eval variants.**
  - **Ending a task:** under the protocol a task ends through two harness tools that act on nothing, `finish(answer)` and `ask_user(question)`, sent with `tool_choice: "required"`. A plan written as text can then no longer end the task as its "answer". The answer or question is saved as plain assistant text.
  - **New `stopped` values:** `asked` (exit 0) and `invalid_reply` (text where a call was required; exit 1, shown as a warning). The daemon's `done` event carries them.
  - **Per model:** `ModelProfile.tool_choice_required`, from xllama's per-model `/v1/models` capabilities, off for Ollama and for xllama without them, on for other OpenAI-compatible servers; `[models."<id>"] tool_choice_required` overrides it.
  - **Measured first:** `xlr model eval --variant protocol-auto|protocol-required|protocol-after-call|protocol-after-call-env-off`. The default stays `auto` (today's loop). On lfm25-8b-a1b the protocol removes plans written as text, but the failures move to the reasoning ceiling, so it is measured again once the server's reasoning budget ships (ADR 0003, amendment of 2026-11-29). In `task` rows, an `asked` run keeps its question as the reply (its language is judged too), and only a `done` run can pass `answer`.
  - MCP tools named `finish` or `ask_user` are exposed as `<server>_finish`/`<server>_ask_user`. Tool arguments with a JSON-schema `minLength` are checked against it.

- **The daemon closes idle sessions** (#68): an open session with no turn, no waiting approval and no controller for `[daemon] idle_close_s` (default 1800 s, `0` never, otherwise at least 60 s) is closed, and its MCP servers stop. The file stays, and the next message reopens it.
- **The web client switches the model and the tool profile and deletes a session (#71).** A settings panel in the chat view offers the chat models the REPL's `/model` offers, a tool profile with its folder, and delete with a confirmation inside the page. The daemon's rules apply: a model it refuses keeps the old one and the page says why, and a tool profile needs a trusted folder. The daemon adds `GET /v1/models`, which returns the picker's rows (`502` when the backend's list cannot be read), and the `done` event carries `session_model`, the session's model, beside `model`, the name the backend's reply gave.
- **Prompt warm-up on xllama.** The interactive REPL has the console evaluate the opening of the next turn while you type: the system message, the tool schemas and the history.
  - **When:** at start and after `/model`, `/tools` and `/lang`, as one single-token request.
  - **Effect:** the first reply reuses that prefix instead of prefilling it. On Series S with qwen3-4b and `-t all`, starting with another model resident and 30 s of typing, the first turn went from 32.1 s to 2.0–4.0 s. It took 8.7 s when the first message made tool retrieval pick a different set.
  - **Never in the way:** a busy console is skipped, never retried, and the conversation's own turn waits for its warm-up instead of getting `503 busy`.
  - **Where it does not run:** never for `xlr run`, evals or other backends.
  - **Daemon:** `POST /v1/sessions/{id}/warm`.

### Changed

- `xlr run --max-steps`, `--max-tokens` and `--temperature` go through a running daemon. They used to keep the run in this process, so it could not use a session the daemon had open (#69). `POST …/messages` takes them as that turn's own limits, not saved with the session.

- The CLI and fullscreen folder prompt support persistent trust for the home workspace and its ordinary subfolders. The home's hidden entries (`.bashrc`, `.config`, `.kube`…) stay out of reach of the tools and are not trusted along with the home. Config edits keep the file's permissions.

- Fullscreen `/tools` opens a profile selector. Workspace edits can be approved for a chat and revoked with `/tools ask`. Temporary folder trust works with the local daemon.

- Fullscreen slash commands show their output in a dismissible panel above the editor. The header prioritizes the model and tool profile and flags context usage from 85%. Reply duration sits below the answer. Token counts and cache reuse are available in `/status`.

- Interactive chat now uses a fullscreen transcript, a fixed editor and a live turn status. You can scroll or prepare a draft while the model responds. Completed replies use Markdown, and resuming a session restores its visible conversation. `--no-alt-screen` keeps the line editor.

- The model picker opens on the model used by the chat. It shows which model the backend has active and lets you scroll through every search result.

- **The reply budget has a ceiling and never exceeds the context** ([ADR 0003](docs/adr/0003-agent-turn-protocol-and-context-budget.md), points 9–10, amended).
  - **Ceiling:** a reasoning model gets up to 1536 tokens, thinking included, or a larger `--max-tokens`. Before, it got "the rest of n_ctx": at n_ctx 8192 (xllama 1.11) one turn of lfm25-8b-a1b took 6000 tokens and 7 minutes of the console.
  - **Calibrated count:** inside an agent run the prompt is counted from the server's own `prompt_tokens` when the request extends the previous one and the server reports `cached_tokens`. The trace's new `counted` field shows the value used.
  - **No room left:** with a calibrated count that leaves less than the server's reserve, `ContextBudgetError` drops tools or compacts, or stops, before sending. An estimate never refuses: the server decides.
- **A reply cut off at `max_tokens` is `stopped: truncated`.** It used to be `done`. Tool calls in it may be partial and never run; a streamed proposal cut off this way used to fail with "reply ended before completing tool calls". `xlr run` exits 1 for it on the agent and chat paths. The daemon's `done` event carries it, and the context count is kept. In `--suite task` a truncated run scores as unfinished.
- **On xllama, `complete()` streams** (`/health` `tools_stream`). This covers the eval, `-o json`, compaction and `doctor`. A long JSON reply used to time out on the client while the console kept generating, and the next request got `503 busy`. A stream keeps the connection alive, and leaving it frees the console.

### Fixed

- `[[hooks]]` commands run in the agent's working folder: the session's folder in the daemon, no longer the folder `xlr daemon start` ran in (#67). A `pre_tool` hook that cannot start (its folder is gone) blocks the call, as exit 2 does; a `post_tool` one is a warning.
- A console on the LAN, or a self-hosted `web_search` engine on it, is no longer reached through `HTTP_PROXY`/`HTTPS_PROXY` from the environment. A corporate proxy broke the connection, or received the prompts (#70). This covers loopback, private, link-local, CGNAT, ULA and `0.0.0.0` addresses, and local names (`localhost`, single-label names, `.localhost`, `.local`, `.lan`, `.home.arpa`, `.internal`). `SSL_CERT_FILE`/`SSL_CERT_DIR` still apply to them. Backends on the internet keep the proxy ([SECURITY.md](SECURITY.md#api-keys-and-network)).

## [0.2.0] - 2026-11-27

Everything since the 0.1.0 scaffold, tagged `v0.2.0`. Entries describe the behaviour at release; intermediate steps are in the git history.

### Added

- `xlr model eval --suite task`: multi-step tasks (`fix`, `change`, `inspect`; 7 cases, IT and EN) run to the end in a fresh copy of a fixture project, scored on the outcome by new checks: `verified` (the harness's verify commands exit 0 on the folder the run left), `scoped` (only the allowed files changed), `finished` (ended with an answer), `answer` (facts an inspect reply must contain) and `looked` (an inspect run read one of the project's files). Commands and verify run only in bubblewrap (`sandbox = "bwrap"`: without it a task case fails with the reason). Summary lines `task_verified`, `task_scoped`, `task_finished`, `median_steps`, and `empty_steps`: requests with no text and no call by `finish_reason`, from each row's per-request `trace`. The `v1` suite, its scores, its summary keys and its saved report names are unchanged; its rows gain the task fields as nulls.
- `xlr run -o json` (and `stream-json`'s `result`) says how each request ended: `trace` has one entry per request (`step`, `finish_reason`, that request's `usage`, `tool_calls`, `empty` for a reply with no text and no call), `finish_reason` is the last request's on the agent path too (it was missing there), and `warnings` lists the run's warnings, which `-o json` used to drop (on the chat path the `length` note now goes there instead of stderr with `json` and `stream-json`). `empty` sets inline `<think>` reasoning aside on both paths. The daemon's `done` event carries `finish_reason` and `trace`, so a run through it reports the same; a daemon started before this version sends neither (restart it with `xlr daemon start`).
- Per-model sampling from the console: on xllama ≥ 1.11 (`/health` `model_sampling`), each model's values come from `/v1/models` `sampling` (`xlr model show` labels them `backend (model)` or `backend (default)`), and requests carry only your `[models."<id>"]` overrides, so the console's manifest is the one place that holds them. Older consoles keep xlr's catalogue values.
- `scripts/console/`: the console measurements behind the LFM2.5 card sampling and the LFM2 parser backports in xllama (`card_sampling_eval.py`, `lfm2_parser_probes.py`), with `--base-url` from the active profile and the rules for the shared console.
- A fake xllama for development and tests (`tests/fakes/xllama.py`, `python -m tests.fakes.xllama`): the v1.10 LAN API shapes with no model, one compute slot, paths picked by markers in the message. `tests/e2e/` runs real `xlr` processes and a real daemon against it (CONTRIBUTING «Testing without a console»).
- The daemon's web client (#46, #47) at `/`: a phone or a browser pastes the token once (kept in that tab), lists and starts sessions, chats with streamed replies, and allows or denies tool calls on cards; a reload resumes the session, a running turn and an open question. Strict CSP, text-only rendering, the token never in a URL. The `turn` event now carries the user's message.
- Sampling per model ([ADR 0002](docs/adr/0002-scalable-structure.md)): `[models."<id>"]` takes `top_p`, `top_k` and `repetition_penalty` besides `temperature`, checked like the other fields. Requests carry `top_k` and `repetition_penalty` only to an xllama console whose `/health` lists them (xllama #609, v1.10); other backends, and older consoles, get only the OpenAI fields. `xlr model show` marks a value the backend would ignore.
- `xlr daemon start --host <address> --allow-lan` (#45): the daemon on a private LAN address for a phone or another PC. It needs an existing token (`xlr daemon token`), refuses public, multicast and reserved addresses, and takes `0.0.0.0`/`::` only with `[daemon] allowed_hosts` (the names clients use). The Host/Origin allowlist follows the bind; a warning at start says it is plain HTTP and the token is the only protection.
- The CLI attaches to a running daemon (#43): `xlr`, `xlr sessions resume`, `xlr run` with tools and the new `xlr attach [ID]` go through it (turns, approvals asked here and answered over the API, Ctrl+C cancels there, `/model` `/tools` `/lang` `/clear` `/compact`); `--no-daemon` keeps them in this process and refuses a session the daemon has open. `--no-save`, `--yolo`, a folder trusted only for this run, `xlr run` with its own step/token/temperature limits, and `xlr run -t none` stay in this process (and refuse a session the daemon has open). Ctrl+C waits for the daemon to end the turn; the session is closed there when the REPL or run ends. The daemon API gains `PATCH /v1/sessions/{id}` (model, tools, cwd, mode `default`/`accept-edits`, language), `GET …/state`, `POST …/clear`, `POST …/compact`, and a deny `reason`.
- Daemon: one console request at a time across sessions, and one controller per session (#44). The lock is per request (`daemon/gate.ConsoleGate`, set as the console client's `compute_gate`): a turn waiting on an approval or a tool holds nothing, so another session's turn runs meanwhile; running turns wait for the console in arrival order, and a new turn while a request is in flight gets `503 busy`. Clients identify with `X-Xlr-Client`; the client that posts a turn or streams it controls the session while it streams, while its turn runs and for 30 s after, and another gets `409 controller_attached` on everything but reads. A cancel also stops a busy-retry wait (`XllamaClient` checks it during the backoff). The daemon shuts down gracefully on SIGHUP as on SIGTERM.
- Tool approvals over the daemon API (#42): an `approval` event, answered with `POST /v1/sessions/{id}/approvals/{approval}` `{"allow"}`; `approval_resolved` says how it ended. Unanswered is a deny: after `[daemon] approval_timeout_s` (300; the rest of that turn's approvals are then denied at once), with no client connected for 30 s since the last one left (a reconnect in time sees the question again), on cancel or shutdown. A cancel wins over an allow that has not run yet. The deny reason reaches the tool result. Approval reasons read "approved/declined by the user" everywhere.
- The daemon runs sessions and turns (#41): `/v1/sessions` (list, create with a trusted `cwd` and a tool profile, read, delete), `POST …/messages` to start a turn, `GET …/events` (SSE, `Last-Event-ID` replay), `POST …/cancel`. One turn at a time in the process (`503 busy` with the busy session; `409` on the same session). Sessions record their `cwd` and tool profile. Cancel is cooperative (`harness/cancel`): between steps, before each tool call and on every streamed line. Tools that need asking are denied until approvals over the API (#42). `POST …/close` forgets an open session. Errors are JSON on every path; trust and the session folder are checked before every turn; stopping the daemon ends turns and event streams at once.
- A bad `[agent]`, `[web]` or `[mcp]` table is reported by the REPL as an error on that turn instead of ending the REPL (the config readers raise; commands still exit with it).
- `xlr model eval`: `abstention` (plain chat asked for files, commands or the web: no invented file names, no claim of tools) and `chat` (ordinary questions, against over-refusal) categories; `empty_replies` counts replies with no text and no call by `finish_reason`, so a reasoning model cut off mid-thought shows as `length`.
- `xlr daemon start|status|token` (#40, optional `[daemon]` extra): the first step of the local runtime daemon. HTTP on a loopback address only (`[daemon] port`, default 8434; `--port 0` picks one). Every request needs a bearer token from a `0600` file in the config dir. `Host`/`Origin` must name the daemon (`403` otherwise), and a missing token gets `401` with `WWW-Authenticate: Bearer`. Only one instance runs at a time (a lock held while it runs). A state file (pid, bind, port, token path) tells other processes where it is, and it counts only while that lock is held, so a file left by a killed daemon is never mistaken for a live one. SIGTERM, SIGHUP and Ctrl+C all remove it. It answers `GET /health` only so far.
- **Inline TUI** (prompt_toolkit + Rich; `--plain-repl` for the basic input):
  - an editor where Enter sends, Alt+Enter adds a line, paste spans lines, history search works and Tab completes commands, profiles, languages and chat models;
  - agent turns stream their text (`--no-agent-stream` waits for whole replies); Ctrl+C clears the draft or cancels the turn;
  - a status bar under the prompt (model, tools, context in use from the backend's count, prompt reuse, saving) and a dim line after each reply (time, tokens, reused prompt share); `/` opens the command menu while typing; tool calls are one line with paths relative to `--cwd` and their result indented under them, also in `xlr run`; `-o stream-json` `tool_call` events carry the call's `args` as an object;
  - the REPL runs on the terminal's alternate screen: clean on open, the terminal restored on exit (also on errors, Ctrl+C and SIGTERM); `--no-alt-screen` opts out;
  - pickers: Esc then Ctrl+C no longer raises "Return value already set";
  - one layout: a one-line header with the notes under it, dimmed notes, yellow warnings and red errors (plain without colour), a transient `thinking…` mark, one-line approval and trust questions with short paths, `/help` grouped (Conversation, Model & tools, Session) with `/help COMMAND`, aliases (`/models`, `/m`, `/q`, `/quit`, `/h`) kept out of the menu, suggestions for mistyped commands;
  - model choice follows one set of rules (`harness/model_choice`): `/model ID` accepts only a chat model the backend serves (case fixed, suggestions for typos, `xlr model pull` for catalogue models not on the console) and keeps the current one otherwise, where it used to accept any string and then fail every turn; every model-dependent setting follows a switch, including the temperature in chat mode and the session header; bare `/model` opens a picker; `-m` and the configured model are checked at startup, and a resumed session's missing model falls back with a note;
  - `/history [N]` shows the last exchanges, `/status` shows model, profile, language, save mode, a context estimate and the last turn's usage (prompt, completion, cached and reasoning tokens when the backend reports them);
  - `sessions resume --pick` searches and selects a saved session, and `--model` overrides the model recorded in its header;
  - session files take one record per turn, written under a per-session lock with a revision check, and `/clear` and `/compact` replace the file atomically. A reader skips a turn record cut short by a crash.
- **Commands:**
  - every LAN API endpoint (`health`, `model pull`, `embed`, `image`, `train status`/`prefs`);
  - `xlr doctor`, config profiles, `--json` on read commands, stdin prompts (`-`), stable exit codes;
  - `xlr discover [--subnet CIDR] [--port] [--save]`:
    - finds xllama consoles on the local network (TCP connect, then `/health` must say `service: xllama`);
    - scans RFC 1918 and link-local IPv4 ranges of ≤1024 addresses only. The default is this machine's network (netmask on Linux), or the /24 around it, with a note, when the network is larger or its size unknown. No proxy;
    - `--save` stores the single console found as `base_url`.
- **Sessions and context:**
  - resumable JSONL sessions (`-c`, `--cid`, `--save`, `xlr sessions … resume`; the REPL saves by default);
  - a client-side context budget;
  - `/compact`:
    - the model summarizes older turns, tool results included, and the summary goes at the start of the latest user message, so roles keep alternating;
    - a transcript too long for `n_ctx` is cut from the oldest side; it refuses only when nothing fits;
    - `/compact trim` is the mechanical ladder;
    - the REPL notes once when the history stops fitting `n_ctx`.
- **Backends and models:**
  - any OpenAI-compatible backend (`backend = "openai"`, `api_key_env`); xllama is auto-detected, and xllama-only commands say so elsewhere;
  - a layered `ModelProfile` with per-field sources (override, backend probe, models.dev, xllama catalogue, defaults), shown by `xlr model show`;
  - `XLR_MODEL`; there is no default model in the code;
  - xllama `/health` capabilities and `/v1/models` metadata (xllama #572) are used when the server reports them;
  - reasoning from `reasoning_content`/`reasoning`/`thinking`, and inline `<think>` blocks.
- **Reply language:** an explicit setting (`language`, `XLR_LANG`, `--lang`, `/lang`, and the opt-in `"system"` for the OS locale), with warnings when the model card does not cover it. `config show` prints the backend and the reply language.
- **Agent harness:**
  - `xlr run` and the REPL, with tool profiles (`none`, `read`, `edit`, `shell`, `web`, `all`), a permission engine, `[[hooks]]` and loop guards;
  - an `<environment_context>` block per turn, stored with it so the history is append-only and the backend's cached prompt prefix stays valid (local LFM2.5-1.2B: ~113 instead of 592–912 tokens re-evaluated per turn);
  - `get_current_time` in every profile (the MCP `time` server pattern). Eval on the local lfm25-1.2b: date, time and cwd questions with tools went from 6/18 to 15/18.
- **Workspace trust:** `xlr trust`, `run --trust`, and a first-run question (always / once / no). Home is never trusted as a whole.
- **OS sandbox for `run_shell` on Linux** (`[agent] sandbox = "auto"|"bwrap"|"off"`, `sandbox_read = [...]`), with bubblewrap:
  - only system directories are visible, read-only;
  - `/tmp`, `/var/tmp`, `/run` and home are empty, so no host sockets are reachable;
  - writes go only to `--cwd`, where `.git` is read-only and secret stores are masked (symlink targets included);
  - no network, and a cleared environment;
  - a cwd containing home, or with more than 50 000 entries to check, is refused. So is a `sandbox_read` path that is home, contains it or is a secret store; secret stores inside read paths are masked;
  - `xlr doctor` reports the sandbox.
- **MCP client** (`[mcp]` extra, official SDK):
  - `[mcp.servers.<name>]` takes `command` (stdio) or `url` (Streamable HTTP, `bearer_token_env` over https only), plus `enabled`, `allow`, `tools`, `env` and `timeout_s`;
  - tools join every profile but `none` and are trimmed per turn by retrieval;
  - the new risk `mcp` asks unless allowed, and `deny` matches `server.tool`;
  - `xlr mcp ls` also names `tools`/`allow` entries the server lacks.
- **Web tools:**
  - `web_search` through SearXNG or the Brave Search API (`[web] search`);
  - `web_fetch` reads public pages only: pinned DNS, redirects re-checked against the address and the permission rules, robots.txt for model-found URLs, 2 MB, text and HTML through the `[web]` extra's trafilatura. It returns the BM25-best passages within 1500 characters;
  - the new risk `web`: searches ask unless `allow_search`, and a fetch runs without asking only for a URL the user typed or a web tool returned, on an `allow_domains` host;
  - with a `[web]` table (even a bare header), both tools join `read`, `edit` and `shell`; `web_search` only with a provider. `in_profiles = false` keeps them to `-t web` and `all`, and without `[web]` the default stays offline;
  - `xlr doctor` checks the provider.
- **Eval suite v1** (`xlr model eval`, 126 cases, `--save/--compare/--variant/--only`):
  - categories: single, irrelevance (12 of its cases are short turns such as "ciao", "ok", "grazie"), multiturn, missing_param, environment (content checks, agent and chat modes), retrieval (23 cases whose tool is one of 12 MCP-style `extra_tools`, and 12 in it/es/fr/de over the built-in `all` profile) and web (12);
  - metrics: `retrieval_recall`, `text_instead_of_call` and `language_match` (the `[eval]` extra);
  - variants: `extra-tools`, `web`, language and environment placements;
  - `--repeat N` and `--seed` (trial t sends seed + t): pass rate with a 95% bootstrap interval over cases, and pass^k (cases that passed every trial);
  - `--compare` is paired, one outcome per case (trials of a case are correlated): the pass-rate change on the common cases with a bootstrap interval, an exact sign test on the cases that got better vs worse (McNemar's exact test with one trial), "within noise" when the interval includes zero; fixed/broken only for cases whose pass rate moved by ≥0.5.
- **Tests:** live contract tests (`tests/live`, gated by `XLR_LIVE_BASE_URL`). MIT licence.

### Changed

- Evals ([ADR 0002](docs/adr/0002-scalable-structure.md)): `harness/evals` is a package (`cases`, `checks`, `runner`, `report`); cases live in `cases/v1/<category>.jsonl` with ids unchanged; scoring is a check registry, so a new check is one entry, and the CLI prints the metrics the report declares. Results store `checks` (name → verdict) instead of `tool_ok`/`args_ok`/`content_ok`/`abstain_ok`; older reports still compare.
- Structure ([ADR 0002](docs/adr/0002-scalable-structure.md)): the layer rule (`api` ← `harness` ← {`ui`, `daemon`} ← `cli`) is a test; `cli/common.py` is split into `cli/state.py`, `cli/agent.py` and `cli/trust.py`; the wire types and parsers move from `api/client.py` to `api/wire.py`. No behaviour change.
- `timeout_s` (config, per profile) and `XLR_TIMEOUT` set how long a reply may stay silent (default 300 s); the timeout error says how to raise it. `xlr doctor` prints the server's version, API contract and capabilities instead of the raw `/health` body. `xlr model eval` also records `completion_tokens`/`reasoning_tokens` and reports `completion_tokens_reasoning`.
- Streamed requests ask for usage (`stream_options.include_usage`): OpenAI and vLLM send it in a stream only when asked; xllama and llama.cpp ignore the field and send it anyway.
- `usage` keeps the OpenAI-style details as flat keys: `cached_tokens` (prompt tokens the backend reused; xllama #595) and `reasoning_tokens` (xllama #585); they were dropped before. `xlr model eval` reports `prompt_tokens_cached`.
- **Breaking:** `xlr` alone opens the REPL. `xlr run` replaces `chat` and `agent` (`-t none` is plain chat; `-o text|json|stream-json`).
- **Breaking:** commands are grouped: `model ls|show|pull|eval`, `config show|set|use|profile …`, `train status|prefs`, `sessions … resume`.
- **Breaking:** exit codes are now config/usage errors 2, unreachable 3, busy 4 and truncated stream 5 (they were all 1).
- The code is split into `api/`, `harness/`, `ui/` and `cli/`.
- A conversation's state and turns live in `harness/runtime.SessionRuntime` (#39), which the REPL and `xlr run` (tool profiles) drive; the REPL only draws it. Same session files and permission outcomes. `xlr run` with tools now saves like the REPL: the model is recorded in the turn, the session is checked for changes on disk before the run, and a save failure (Ctrl+C during it included) is reported as "Turn not saved or added to the conversation: …". Session headers keep fields this version does not know, so a newer version's `cwd` survives `/clear` and `/compact`.
- `503 busy` is retried for up to `--wait` seconds before a reply starts.
- When a profile has more tools than the model's `max_tools`, BM25 retrieval picks the ones each turn offers, kept in profile order so an unchanged set sends the same bytes. It indexes names, descriptions and parameters (as Anthropic's tool search does), and ties keep profile order. Built-in tools also carry everyday words in it/es/fr/de/pt (`harness/tools/keywords.py`, indexed, never sent to the model): an Italian "cerca online le ultime notizie" with `/tools all` on a 6-tool model offered no web tool before.
- `list_dir` behaves like `ls`: dotfiles only with `all=true`, and secret stores are never listed.
- Tool errors say what to do: a missing argument asks the model not to guess and to ask the user; a `read_file`/`edit_file` path that is a directory or does not exist points to `list_dir` or asking. Unknown arguments list the valid ones. The eval records `asked_after_error` for `missing_param` (a second step after a tool error).
- Tool descriptions say paths are relative, with an example. `read_file` success on lfm25-1.2b went from 0/8 to 4/8 with that change alone.
- `-t auto` is an alias of `all`, which `/tools auto` in the REPL now accepts too.

### Removed

- The keyword tool router, stopword language detection, the "claimed action" retry and the translated-weekday date line. Retrieval, the explicit language setting and the environment block replace them.

### Fixed

- `xlr run --temperature` reaches the request with tools on, the default; only plain chat (`-t none`) used it. Explicit sampling values now go through one place (`ModelProfile.with_overrides`), which also fixes `scripts/console/card_sampling_eval.py` on consoles that apply their own model values: its card arm was sent as the base arm.
- `xlr model eval`: `pass_rate`, `pass_all_trials` and `--compare` ignored the abstention check (they re-implemented a case's pass without it), so a failed abstention case counted as passed there. They now share one definition with the summary.
- Plain chat (`-t none`, or an untrusted folder such as home) tells the model that no tools are available, so it no longer claims it can read files or invents a folder listing; the REPL says so at startup too. The agent's system message is rebuilt every run and no longer saved in the session (a first agent turn after chat turns used to store it mid-history). Tool retrieval also uses the previous user request, so a follow-up such as "riprova" finds the tools the request before it needed; the evals do the same and gain follow-up cases.
- **Reasoning models:**
  - they could spend the whole reply on thinking and answer nothing (lfm25-8b-a1b on the console: 656 prompt tokens, 512 generated inside `<think>`, n_ctx 2048). Their reply budget (`reply_budget`/`request_budget`) is now what the fitted prompt leaves in `n_ctx`, on the agent, chat, REPL and eval paths. Live, the replies used 751 and 767 tokens, and both answered;
  - an empty reply cut at `max_tokens` now says so;
  - an empty answer is stored as `""`;
  - `/thinking on` shows reasoning on the agent path too.

  With this fix, lfm25-8b-a1b on the console went from 77/79 to 79/79 on the suite as it was then.
- **Errors and hints:**
  - a 404 from a wrong base URL no longer claims the model is missing;
  - catalogue 404s on `model pull` no longer blame the base URL, and ids match case-insensitively;
  - hints name the current commands (`xlr config set`, `xlr model ls`, `xlr model pull`).
- **Streams:**
  - a stream that ends without `[DONE]` is reported (exit 5) instead of looking complete;
  - `finish_reason: length` is reported;
  - `pull` fails if the stream ends before `success`;
  - missing tool-call ids are numbered as the server numbers them.
- **Sessions and the agent loop:**
  - resumed sessions no longer duplicate a message or lose the system prompt;
  - a doom-loop stop answers every pending tool call, and only consecutive repeats count;
  - the agent never runs a tool it stopped offering, and an overflow that cannot shrink is raised at once;
  - plain-path turns after agent turns send plain history (no tool messages).
- **CLI:**
  - stdin is read only for `-` or an empty prompt, so idle stdin never hangs;
  - `config set` keeps the other keys in the config file;
  - the trust prompt in the home directory offers only once/no (it used to accept "always" and silently not save it);
  - the default model is a chat model: after `xlr embed` the console's resident model is the embedder, and `xlr`, `run` and `doctor` would have sent chat to it; `model ls` marks embedding and image models (from `/v1/models` `kind`/`role`/`capabilities`, xllama #572, or the catalogue);
  - `[models."<id>"]` overrides are type-checked: `tools = "false"` meant true, `languages = "en"` became `('e','n')`, `n_ctx = "4k"` crashed, `max_tools = 0` silently removed every tool, and unknown keys were ignored; each is now a config error (exit 2) naming the setting;
  - a read timeout in the middle of a streamed reply keeps the text that arrived (exit 5), like a dropped connection;
  - the token estimate counts `reasoning_content` kept in history (`keep_reasoning`);
  - eval chat cases score the answer, not inline `<think>` text;
  - `sessions ls` and `sessions resume --pick` read without the store lock: they failed with "Session store is busy" while another `xlr` was saving a turn, and the lock was ~40% of the listing time (500 sessions × 400 messages: 0.57–0.86 s → 0.36–0.44 s);
  - the trust prompt takes a key or a whole word ("oa" was read as "once") and shows the default once;
  - `xlr model eval --compare` counted content-check failures as passes;
  - the `--variant` help lists every variant;
  - eval chat cases skipped the context fit the REPL and `run` apply; the three paths now share `turn.fit_chat`.
  - `xlr config set --help` and `config profile add --help` crashed on `[/v1]` (Rich markup); a test now renders every command's help.

### Security

- The HTTP client never follows redirects, so a prompt is never re-sent to another host.
- `grep` checks every file it visits: no secrets, and no symlinks out of cwd.
- Protected names match case-insensitively and by prefix (`.env.local`, `.envrc`, `.GIT`).
- xlr's own config and data directories are never written by tools, so a model cannot grant itself `allow_shell` or hooks.
- `deny` rules also match the resolved cwd-relative path (`./x`, absolute paths).
- `allow_shell` never auto-allows arguments with `/`, `~`, `..` or `$`.

## [0.1.0] scaffold

### Added

- Private scaffold for `xlr`, a thin remote CLI for the xllama LAN API.
- Config resolution: `--base-url`, then `XLR_BASE_URL`, then a platformdirs config file.
- `xlr models` (`GET /v1/models`) with `[active]` on the loaded model.
- `xlr chat` (`POST /v1/chat/completions`), including `--stream` SSE until `data: [DONE]`.
- Error mapping for unreachable API, HTTP 503 busy, and HTTP 404 missing model.

### Changed

- `xlr --help` states that the LAN API is plain HTTP with no authentication and is for a trusted LAN or a private tunnel.
- HTTP client does not follow redirects.
- An SSE stream that closes without `data: [DONE]` is an error.

[Unreleased]: https://github.com/gianlucamazza/xllama-remote/compare/v0.21.2...HEAD
[0.21.2]: https://github.com/gianlucamazza/xllama-remote/compare/v0.21.1...v0.21.2
[0.21.1]: https://github.com/gianlucamazza/xllama-remote/compare/v0.21.0...v0.21.1
[0.21.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.18.1...v0.19.0
[0.18.1]: https://github.com/gianlucamazza/xllama-remote/compare/v0.18.0...v0.18.1
[0.18.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.16.1...v0.17.0
[0.16.1]: https://github.com/gianlucamazza/xllama-remote/compare/v0.16.0...v0.16.1
[0.16.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.13.1...v0.14.0
[0.13.1]: https://github.com/gianlucamazza/xllama-remote/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.12.2...v0.13.0
[0.12.2]: https://github.com/gianlucamazza/xllama-remote/compare/v0.12.1...v0.12.2
[0.12.1]: https://github.com/gianlucamazza/xllama-remote/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.11.3...v0.12.0
[0.11.3]: https://github.com/gianlucamazza/xllama-remote/compare/v0.11.2...v0.11.3
[0.11.2]: https://github.com/gianlucamazza/xllama-remote/compare/v0.11.1...v0.11.2
[0.11.1]: https://github.com/gianlucamazza/xllama-remote/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/gianlucamazza/xllama-remote/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/gianlucamazza/xllama-remote/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/gianlucamazza/xllama-remote/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/gianlucamazza/xllama-remote/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/gianlucamazza/xllama-remote/releases/tag/v0.2.0

# SPDX-License-Identifier: MIT
"""Drive one REPL turn at a time while the fullscreen editor stays responsive."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from xllama_remote.harness.cancel import CancelToken
from xllama_remote.harness.tools.registry import ALIASES as TOOL_ALIASES
from xllama_remote.ui import logfile, output
from xllama_remote.ui.fullscreen import ChatHeader, FullscreenChat
from xllama_remote.ui.repl import Repl

log = logging.getLogger(__name__)


def chat_header(repl: Repl) -> ChatHeader:
    tools = TOOL_ALIASES.get(repl.state.tools, repl.state.tools)
    used, reported = repl.context_tokens()
    capacity = repl.state.n_ctx
    notices = []
    if capacity > 0 and used * 100 >= capacity * 85:
        notices.append(f"ctx {'' if reported else '~'}{used * 100 // capacity}%")
    if repl.session is None:
        notices.append("not saved")
    return ChatHeader(
        model=repl.state.model or "console default",
        backend=repl.where or repl.backend_kind,
        profile="chat only" if tools == "none" else f"tools: {tools}",
        notices=tuple(notices),
    )


def run_fullscreen(repl: Repl, model_ids: Callable[[], Sequence[str]]) -> None:
    with logfile.to_file() as log_file:
        _run(repl, model_ids, f" · details in {logfile.shown(log_file)}" if log_file else "")


def _run(repl: Repl, model_ids: Callable[[], Sequence[str]], error_hint: str) -> None:
    title = chat_header(repl)

    screen = FullscreenChat(header=lambda: title, models=model_ids)
    screen.error_hint = error_hint
    repl.attach_screen(screen)

    def refresh_header() -> None:
        # On the turn worker, right after a change of model, tools or language:
        # the header shows it during the turn, not only when the turn ends.
        nonlocal title
        title = chat_header(repl)

    repl.on_state = refresh_header
    repl.choose_trust = screen.choose_trust
    repl.pick_tools = screen.choose_tools
    repl.ask_write = screen.approve_write
    repl.modal_approve = screen.confirm
    repl.startup()

    def turn(line: str) -> None:
        nonlocal title
        try:
            with output.diagnostics_to(repl.err):
                keep_open = repl.process_line(line)
                title = chat_header(repl)
                if not keep_open:
                    screen.stop()
        except Exception as exc:
            # process_line shows the errors a user can act on (XlrError) itself;
            # what gets here is a bug: name it and keep its traceback in the log.
            log.exception("turn failed")
            text = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            screen.write(f"{output.literal(text)}{error_hint}\n", role="error")
        finally:
            screen.finish()

    def interrupt() -> None:
        if repl.cancel is not None:
            repl.cancel.cancel()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="xlr-turn") as executor:

        def submit(line: str) -> None:
            repl.cancel = CancelToken()
            executor.submit(turn, line)

        try:
            screen.run(submit, interrupt)
        finally:
            interrupt()

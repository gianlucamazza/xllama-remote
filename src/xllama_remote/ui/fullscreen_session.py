# SPDX-License-Identifier: MIT
"""Drive one REPL turn at a time while the fullscreen editor stays responsive."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from xllama_remote.harness.cancel import CancelToken
from xllama_remote.ui import output
from xllama_remote.ui.fullscreen import ChatHeader, FullscreenChat
from xllama_remote.ui.repl import Repl


def run_fullscreen(repl: Repl, model_ids: Callable[[], Sequence[str]]) -> None:
    def status() -> ChatHeader:
        return ChatHeader(
            model=repl.state.model or "console default",
            backend=repl.where or repl.backend_kind,
            details=repl.status_details(),
        )

    title = status()

    screen = FullscreenChat(header=lambda: title, models=model_ids)
    repl.attach_screen(screen)
    repl.confirm = screen.confirm
    repl.modal_approve = screen.confirm
    repl.startup()

    def turn(line: str) -> None:
        nonlocal title
        try:
            with output.diagnostics_to(repl.err):
                keep_open = repl.process_line(line)
                title = status()
                if not keep_open:
                    screen.stop()
        except Exception as exc:
            screen.write(f"{output.literal(str(exc))}\n", role="error")
        finally:
            screen.finish()

    def interrupt() -> None:
        if repl.cancel is not None:
            repl.cancel.cancel()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="xlr-turn") as executor:

        def submit(line: str) -> None:
            repl.cancel = CancelToken()
            screen.write_user(line)
            executor.submit(turn, line)

        try:
            screen.run(submit, interrupt)
        finally:
            interrupt()

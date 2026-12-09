# SPDX-License-Identifier: MIT
"""Slash command names, input recognition and help shared by both terminal editors."""

from __future__ import annotations

# name → (arguments, one-line help, group); completion, /help and dispatch use it.
COMMANDS = {
    "/history": (" [N]", "show the last N exchanges (default 5)", "Conversation"),
    "/compact": (" [trim]", "summarize older turns, or drop them with trim", "Conversation"),
    "/clear": ("", "forget the conversation", "Conversation"),
    "/copy": (" [N]", "copy the last answer (or the Nth last) to the clipboard", "Conversation"),
    "/model": (" [ID]", "switch model, or pick one from a list", "Model & tools"),
    "/tools": (
        " [PROFILE|ask]",
        "choose a profile or restore write confirmations",
        "Model & tools",
    ),
    "/thinking": (" on|off", "show the reasoning of thinking models", "Model & tools"),
    "/lang": (" CODE|auto", "reply language (it, en, es…); auto = mirror you", "Model & tools"),
    "/voice": (
        " [ID]",
        "speak a message: record, transcribe on the console (Ctrl+G)",
        "Model & tools",
    ),
    "/sessions": (" [ID]", "open another saved session, or pick one", "Session"),
    "/new": ("", "start a new session with these tools and folder", "Session"),
    "/status": ("", "model, tools, context and the last turn's tokens", "Session"),
    "/help": (" [COMMAND]", "this list, or one command in detail", "Session"),
    "/exit": ("", "quit (Ctrl+D works too)", "Session"),
}
ALIASES = {"/models": "/model", "/m": "/model", "/quit": "/exit", "/q": "/exit", "/h": "/help"}
DETAILS = {
    "/model": "/model ID switches to a chat model the backend serves; a mistyped id gets "
    "suggestions. Bare /model opens a picker (a list with --plain-repl).\n"
    "Context, tool count, reply budget and sampling follow the model. The choice is "
    "also saved as the default for the next start (xlr model use shows or changes it).",
    "/tools": "/tools opens the fullscreen profile selector. /tools ask restores write approvals. "
    "/tools PROFILE sets the tools offered to the model: none (plain chat), "
    "read, edit, shell, web, all. The status bar shows the current one.",
    "/compact": "/compact asks the model to summarize older turns (kept facts survive); "
    "/compact trim just drops them, with no request.",
    "/history": "/history N shows the last N exchanges (1–50) of this conversation.",
    "/lang": "/lang it|en|… fixes the reply language; /lang auto lets the model mirror you.",
    "/voice": "/voice (or Ctrl+G) records from the microphone; Enter or Ctrl+G stops and the "
    "console transcribes it into the draft, which you read before sending. Esc discards. At most "
    "30 s. /voice ID picks the speech model (default: the first downloaded). Needs the voice "
    "extra (pip install 'xllama-remote[voice]') and PortAudio.",
    "/thinking": "/thinking on shows the reasoning of thinking models; off hides it.",
    "/status": "/status shows model, tools, language, saving, context and token counts.",
    "/clear": "/clear forgets the conversation (and empties a saved session).",
    "/sessions": "/sessions opens a picker of saved sessions (a list with --plain-repl); "
    "Enter reopens one in place of this chat, Del twice deletes one (never this chat's). "
    "/sessions ID (or the start of an ID) opens that session.",
    "/new": "/new leaves this chat (it stays saved) and starts a new session with the same "
    "tools and folder.",
    "/copy": "/copy copies the last answer, /copy N the Nth last, to the clipboard. The "
    "terminal sets it (OSC 52), so it works over SSH; a terminal without OSC 52 ignores it. "
    "To select text with the mouse in the fullscreen chat, hold Shift.",
}
KEYS = (
    "Keys: Enter sends · Alt+Enter new line · Tab completes · ↑ history · Ctrl+R search"
    " · Ctrl+X Ctrl+E editor · in fullscreen: Ctrl+F find · Ctrl+O tool output"
    " · PgUp/PgDn, Ctrl+↑↓, Home/End scroll · Shift+drag selects text"
)


def help_text(topic: str = "") -> str:
    """Commands by group, or one command (aliases accepted) in detail."""
    if topic:
        name = topic if topic.startswith("/") else "/" + topic
        name = ALIASES.get(name, name)
        if name in COMMANDS:
            args, line, _ = COMMANDS[name]
            return DETAILS.get(name, f"{name}{args}  {line}")
        return f"no command {topic}" + suggest_command(name)
    groups: dict[str, list[str]] = {}
    for name, (args, line, group) in COMMANDS.items():
        groups.setdefault(group, []).append(f"  {name + args:<19}{line}")
    blocks = [f"{group}\n" + "\n".join(rows) for group, rows in groups.items()]
    return "\n".join(blocks) + "\n" + KEYS


def suggest_command(name: str) -> str:
    import difflib

    close = difflib.get_close_matches(name, [*COMMANDS, *ALIASES], n=1, cutoff=0.75)
    return f" (did you mean {ALIASES.get(close[0], close[0])}?)" if close else " (try /help)"


def starts_command(text: str, *, single_line: bool = True) -> bool:
    """An interactive command occupies one line. A multiline paste is a chat message."""
    return text.lstrip().startswith("/") and (
        not single_line or ("\n" not in text and "\r" not in text)
    )

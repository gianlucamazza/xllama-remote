# SPDX-License-Identifier: MIT
"""The reply language as an explicit user setting.

Not detected: harnesses (Codex, opencode, Aider) let the model mirror the
user, and Claude Code exposes a ``language`` setting. xlr does the same:
``language = "it"`` in config.toml or a profile, ``--lang``, or ``/lang`` in
the REPL renders one system line (Anthropic: "state the target language
explicitly… in the system prompt"); ``"system"`` reads the OS locale
(opt-in, never the default: Aider's FAQ shows locale surprises).
``ModelProfile.languages`` (model card) warns when the chosen model does not
list that language.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

NAMES = {
    "ar": "Arabic",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "th": "Thai",
    "tr": "Turkish",
    "zh": "Chinese",
}


Style = Literal["short", "full"]
# Chosen by `xlr model eval` (suite v1, 79 cases, local lfm25-1.2b, 2026-11-25),
# with run-to-run noise of about ±3 cases:
#   base 57 (language 18/20) · mirror 60 (21/23) · lang 61 (25/25) · lang-full 61 (23/23)
# An explicit language fixes the reply language; the long wording and the
# mirror line add nothing measurable, so the short line stays and mirror is off.
DEFAULT_STYLE: Style = "short"
DEFAULT_MIRROR = False

FULL = (
    " Always reply in {name}, even if the user writes in another language. Keep code, "
    "identifiers, commands, file paths and quoted errors unchanged."
)
MIRROR = " Reply in the same language as the user's latest message."


def from_locale(environ: Mapping[str, str] | None = None) -> str | None:
    """``language = "system"``: the gettext order LC_ALL > LC_MESSAGES > LANG.

    C/POSIX and English locales mean "no preference" (the model mirrors).
    """
    env = environ if environ is not None else os.environ
    for key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        value = env.get(key, "")
        if value:
            code = value.split(".")[0].split("_")[0].lower()
            return None if code in ("c", "posix", "en", "") else code
    return None


def normalize(code: str | None) -> str | None:
    """``"IT"``/``"it-IT"``/``"Italian"`` → ``"it"``; ``"system"`` → OS locale; empty → None."""
    if not code or not code.strip() or code.strip().lower() in ("auto", "off"):
        return None
    raw = code.strip()
    if raw.lower() == "system":
        return from_locale()
    for iso, name in NAMES.items():
        if raw.lower() == name.lower():
            return iso
    return raw.split("-")[0].split("_")[0].lower()


def instruction(code: str | None, style: Style | None = None, *, mirror: bool | None = None) -> str:
    """The system-prompt line for the reply language ("" when unset and not mirroring)."""
    iso = normalize(code)
    if not iso:
        return MIRROR if (DEFAULT_MIRROR if mirror is None else mirror) else ""
    name = NAMES.get(iso, iso)
    if (style or DEFAULT_STYLE) == "full":
        return FULL.format(name=name)
    return f" Reply in {name}."

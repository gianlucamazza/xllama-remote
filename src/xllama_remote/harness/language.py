# SPDX-License-Identifier: MIT
"""The reply language as an explicit user setting.

Not detected: harnesses (Codex, opencode, Aider) let the model mirror the
user, and Claude Code exposes a ``language`` setting. xlr does the same:
``language = "it"`` in config.toml or a profile, ``--lang``, or ``/lang`` in
the REPL renders one system line. ``ModelProfile.languages`` (model card)
warns when the chosen model does not list that language.
"""

from __future__ import annotations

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


def normalize(code: str | None) -> str | None:
    """``"IT"``/``"it-IT"``/``"Italian"`` → ``"it"``; None/empty → None."""
    if not code or not code.strip():
        return None
    raw = code.strip()
    for iso, name in NAMES.items():
        if raw.lower() == name.lower():
            return iso
    return raw.split("-")[0].split("_")[0].lower()


def instruction(code: str | None) -> str:
    """The system-prompt line for a configured language ("" when unset)."""
    iso = normalize(code)
    if not iso:
        return ""
    return f" Reply in {NAMES.get(iso, iso)}."

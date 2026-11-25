# SPDX-License-Identifier: MIT
"""Detect the user's language so the harness can say it explicitly.

Small models drift to English when the context (tool schemas, system prompt)
is English, and they do not follow "reply in the user's language" reliably.
Measured on the console (lfm25-1.2b-instruct, lfm25-350m): an explicit
``Reply in Italian.`` at the end of the system prompt keeps replies in
Italian with and without tools; the generic instruction does not. Detection
is a stopword vote: no dependency, no network, good enough for a hint.
"""

from __future__ import annotations

import re

STOPWORDS: dict[str, frozenset[str]] = {
    "Italian": frozenset(
        "il lo la gli le un una di che è e non per con su come cosa sono sei ciao "
        "grazie perché mai quali quale dove questo questa qui nella nel del della "
        "mi ti ci vi fammi dimmi spiegami puoi voglio file cartella siamo".split()
    ),
    "Spanish": frozenset(
        "el la los las un una de que es y no por con como qué hola gracias por qué "
        "cuál dónde este esta aquí puedes quiero archivo carpeta estamos".split()
    ),
    "French": frozenset(
        "le la les un une de que est et ne pas pour avec comme quoi bonjour merci "
        "pourquoi quel où ce cette ici peux veux fichier dossier sommes".split()
    ),
    "German": frozenset(
        "der die das ein eine und ist nicht für mit wie was hallo danke warum "
        "welche wo dieser hier kannst ich will datei ordner sind".split()
    ),
    "Portuguese": frozenset(
        "o a os as um uma de que é e não para com como olá obrigado porque "
        "qual onde este esta aqui pode quero arquivo pasta estamos".split()
    ),
    "English": frozenset(
        "the a an of that is and not for with how what hello hi thanks why which "
        "where this here can you i want file folder are".split()
    ),
}
WORD = re.compile(r"[a-zà-ÿ']+")


def detect(text: str) -> str | None:
    """Best-guess language name, or None when there is no clear signal."""
    words = [w.strip("'") for w in WORD.findall(text.lower())]
    if not words:
        return None
    scores = {lang: sum(w in stop for w in words) for lang, stop in STOPWORDS.items()}
    best = max(scores, key=lambda k: scores[k])
    ranked = sorted(scores.values(), reverse=True)
    if ranked[0] == 0 or ranked[0] == ranked[1]:
        return None
    return best


def instruction(language: str | None) -> str:
    return f" Reply in {language}." if language else ""

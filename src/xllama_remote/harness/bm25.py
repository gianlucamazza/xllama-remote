# SPDX-License-Identifier: MIT
"""Okapi BM25 over short documents: tool descriptions and web page passages.

Text is lowercased, a URL becomes the one term ``url``, and function words
are dropped. Without that, "download the page https://example.com" ranked
Slack, browser and calendar tools above ``fetch`` through "the", "com" and
"example" (suite v1, retrieval-9, 2026-12-02): a word every description has
still adds to a score, and a URL's pieces match words they do not mean.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[^\W_]+")  # letters and digits in any script, "_" splits
URL = re.compile(r"\b(?:[a-z][a-z0-9+.-]*://|www\.)\S+", re.IGNORECASE)

# Articles, prepositions, pronouns, conjunctions, auxiliaries and question
# words of the languages the built-in tools' retrieval words cover
# (tools/keywords.py: en, it, es, fr, de, pt), as the tokenizer splits them
# ("what's" -> "what", "s"; "l'ultima" -> "l", "ultima"). Only closed-class
# words: a content word stays even when it is common, and none of these may
# be a retrieval word (tested).
FUNCTION_WORDS: dict[str, str] = {
    "en": (
        "a about also am an and any are as at be been being but by can could d did do does "
        "for from had has have he her his how i if in into is it its just ll m me my no not "
        "of on or our please re s she should so some t than that the their them then there "
        "these they this those to too us ve very was we were what when where which who whom "
        "whose why will with would you your"
    ),
    "it": (
        "a agli ai al alla alle allo anche c che chi ci col come con cos cosa cui da dagli "
        "dai dal dalla dalle degli dei del della delle dello di dove e ed fra gli ha hai "
        "hanno ho il in io l la le lei lo loro lui ma mi mia mie miei mio ne negli nei nel "
        "nella nelle nello noi non o perché più quale quali quando quanta quante quanti "
        "quanto quella quelle quelli quello questa queste questi questo se si sono su sua sue "
        "sui sul sulla sulle suo suoi te ti tra tu tua tue tuo tuoi un una uno vi voi è"
    ),
    "es": (
        "a al con cuál cuándo cuánto cómo de del dónde el ella ellos en entre es esa ese eso "
        "esta estas este esto estos estoy está están hay la las le les lo los me mi mis muy "
        "más nos o para pero por quién qué se sin sobre su sus también te tu tus u un una "
        "unas unos y ya"
    ),
    "fr": (
        "a au aux avec c ce ces cet cette comment d dans de des du elle elles en est et eux "
        "il ils j je l la le les leur leurs lui m ma mais me mes moi mon n ne nos notre nous "
        "on ou où par pas pour qu quand que quel quelle quelles quels qui quoi s sa sans se "
        "ses son sont sur t ta te tes ton très un une vos votre vous y à êtes"
    ),
    "de": (
        "aber am an auch auf aus bei bin bist das dass dein deine dem den der des dich die "
        "dies diese dieser dieses dir durch ein eine einem einen einer eines er es euch für "
        "habe haben hast hat ich ihr ihre im in ist kein keine mein meine mich mir mit nach "
        "nicht noch nur ob oder schon sehr seid sein seine sie sind um und uns unser von vor "
        "war waren warum was welche welcher welches wenn wer wie wir wo zu zum zur über"
    ),
    "pt": (
        "a aos as com da das de do dos e ela ele eles em essa esse eu isso isto lhe mas meu "
        "minha na nas no nos não nós o os pela pelo qual quem se seu sua são um uma umas uns "
        "à"
    ),
}
STOP_WORDS = frozenset(w for words in FUNCTION_WORDS.values() for w in words.split())


def tokens(text: str) -> list[str]:
    words = TOKEN.findall(URL.sub(" url ", text.lower()))
    return [w for w in words if w not in STOP_WORDS]


def scores(docs: list[str], query: str, *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """BM25 score of ``query`` against each of ``docs``."""
    toks = [tokens(d) for d in docs]
    avg = sum(map(len, toks)) / max(len(toks), 1) or 1.0
    df: Counter[str] = Counter(term for doc in toks for term in set(doc))
    n = len(toks)
    q = tokens(query)

    def score(doc: list[str]) -> float:
        tf = Counter(doc)
        total = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            total += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / avg))
        return total

    return [score(doc) for doc in toks]


def rank(docs: list[str], query: str) -> list[int]:
    """Indices of ``docs``, best match first; ties keep the given order."""
    result = scores(docs, query)
    return sorted(range(len(docs)), key=lambda i: -result[i])

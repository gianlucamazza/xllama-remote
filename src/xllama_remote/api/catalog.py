# SPDX-License-Identifier: MIT
"""xllama catalogue adapter: model facts for xllama servers that do not report them.

Used by ``harness/models.py`` only when ``backend = xllama``, as one layer
below user overrides and backend reports. Since xllama #572, ``/v1/models``
carries ``n_ctx``, ``kind``, ``role``, display name and capabilities, and the
backend layer wins; this table covers older servers (1.7/1.8 builds that
return only ids). Context sizes and display names come from xllama's
``uwp/models/manifest.json``; entries without ``n_ctx`` use ``kDefaultNCtx``
(2048, ``include/xllama/inference_params.h``).

Models to download are never suggested from this table: they come from the
console's own ``GET /api/catalog`` (``harness/model_choice``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from xllama_remote.api.wire import NOT_CHAT_ROLES

DEFAULT_N_CTX = 2048

Kind = Literal["ort-genai", "gguf", "diffusion"]


@dataclass(frozen=True)
class CatalogEntry:
    display: str
    kind: Kind
    role: str = ""
    n_ctx: int = DEFAULT_N_CTX
    tools: bool = False  # tested for tool proposals
    reasoning: bool = False  # emits <think>…</think> before answering
    languages: tuple[str, ...] | None = None  # from the model card
    # Model card sampling recommendations; None = the server's default.
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    # Where the turn's environment block goes when an eval chose for this
    # model (harness/environment Placement); None = the harness default.
    environment: str | None = None


CATALOG: dict[str, CatalogEntry] = {
    "smollm2-360m-cpu-int4": CatalogEntry("SmolLM2 360M (CPU int4)", "ort-genai"),
    "smollm2-360m-dml-fp16-v2": CatalogEntry("SmolLM2 360M (GPU fp16)", "ort-genai"),
    "smollm2-1.7b-cpu-int4": CatalogEntry("SmolLM2 1.7B (CPU int4)", "ort-genai"),
    "qwen35-0.8b": CatalogEntry("Qwen3.5 0.8B", "gguf"),
    "gemma3-270m": CatalogEntry("Gemma 3 270M", "gguf"),
    "gemma4-e2b": CatalogEntry("Gemma 4 E2B", "gguf"),
    "lfm25-230m": CatalogEntry("LFM2.5 230M", "gguf", tools=True),
    # Environment block in the system message: suite v1 on Series S
    # (1.12.0.3509, 2026-12-02, 2 trials) env-system 215/320 against env-user
    # 181/320, abstention 24/42 against 6/42, empty replies 2 against 30. As a
    # user message the block read as a request ("environment_context.txt").
    "lfm25-350m": CatalogEntry("LFM2.5 350M", "gguf", tools=True, environment="system"),
    "lfm25-1.2b-instruct": CatalogEntry("LFM2.5 1.2B Instruct", "gguf", tools=True),
    "lfm2-2.6b": CatalogEntry("LFM2 2.6B", "gguf", tools=True),
    "llama32-3b": CatalogEntry("Llama 3.2 3B", "gguf", tools=True),
    "qwen25-coder-0.5b": CatalogEntry("Qwen2.5 Coder 0.5B", "gguf", "coding", 4096),
    "qwen25-coder-1.5b": CatalogEntry("Qwen2.5 Coder 1.5B", "gguf", "coding", 4096),
    "phi4-mini": CatalogEntry("Phi-4 mini", "gguf", n_ctx=4096),
    "qwen3-1.7b": CatalogEntry("Qwen3 1.7B", "gguf"),
    "lfm25-1.2b-thinking": CatalogEntry("LFM2.5 1.2B Thinking", "gguf", tools=True, reasoning=True),
    "embed-bge-m3": CatalogEntry("BGE-M3", "gguf", "embedding", 8192),
    "embed-nomic-v2-moe": CatalogEntry("Nomic Embed Text v2 MoE", "gguf", "embedding", 512),
    "sd-turbo-fp16": CatalogEntry("SD-Turbo", "diffusion"),
    # Tools measured by xlr on a Series S (2026-11-25): 4/4 correct calls
    # (list_dir, read_file), ~140 reasoning tokens, 10–15 s per turn.
    "lfm25-8b-a1b": CatalogEntry("LFM2.5 8B-A1B MoE", "gguf", tools=True, reasoning=True),
}

# Model-card facts (huggingface.co/LiquidAI/<model>, read 2026-12-08). Every
# LFM card lists English, Arabic, Chinese, French, German, Japanese, Korean and
# Spanish; the 350M adds Portuguese, and the 230M and 8B-A1B add Portuguese
# and Italian. Temperature 0.1 is the LFM2.5 cards' value. The sampling here
# only serves consoles before xllama v1.11: from v1.11 the server applies each
# model's values itself (model_sampling, ADR 0002), and a request carries only
# the user's overrides.
# Llama 3.2: English, German, French, Italian, Portuguese, Hindi, Spanish, Thai.
LFM_LANGS = ("en", "ar", "zh", "fr", "de", "ja", "ko", "es")
LFM_LANGS_BY_MODEL = {
    "lfm25-350m": (*LFM_LANGS, "pt"),
    "lfm25-230m": (*LFM_LANGS, "pt", "it"),
    "lfm25-8b-a1b": (*LFM_LANGS, "pt", "it"),
}
LLAMA32_LANGS = ("en", "de", "fr", "it", "pt", "hi", "es", "th")
for _id, _entry in list(CATALOG.items()):
    if _id.startswith(("lfm25-", "lfm2-")):
        _langs = LFM_LANGS_BY_MODEL.get(_id, LFM_LANGS)
        CATALOG[_id] = replace(_entry, languages=_langs, temperature=0.1)
CATALOG["llama32-3b"] = replace(CATALOG["llama32-3b"], languages=LLAMA32_LANGS)


def entry(model_id: str | None) -> CatalogEntry | None:
    return CATALOG.get(model_id or "")


def n_ctx(model_id: str | None) -> int:
    found = entry(model_id)
    return found.n_ctx if found else DEFAULT_N_CTX


def display(model_id: str | None) -> str | None:
    found = entry(model_id)
    return found.display if found else None


def reasoning(model_id: str | None) -> bool:
    found = entry(model_id)
    return bool(found and found.reasoning)


def tools_validated(model_id: str | None) -> bool:
    found = entry(model_id)
    return bool(found and found.tools)


def facts(model_id: str, reported: dict[str, Any] | None = None) -> dict[str, str | None]:
    """Display name, kind and role: what ``/v1/models`` reports (xllama #572)
    first, this table for servers that report only ids."""
    raw = reported or {}
    known = entry(model_id)

    def pick(key: str, fallback: str | None) -> str | None:
        value = raw.get(key)
        return value if isinstance(value, str) and value else fallback

    return {
        "display": pick("display", known.display if known else None),
        "kind": pick("kind", known.kind if known else None),
        "role": pick("role", (known.role or None) if known else None),
    }


def is_chat(model_id: str, reported: dict[str, Any] | None = None) -> bool:
    """False for embedding, speech-to-text, rerank and image models, which
    must not be picked for chat: on xllama they share the single resident
    session, so after ``xlr embed`` the active model is the embedder, and a
    Whisper or reranker id cannot answer a chat request."""
    caps = (reported or {}).get("capabilities")
    if isinstance(caps, dict) and caps.get("embedding") is True:
        return False
    found = facts(model_id, reported)
    return found["role"] not in NOT_CHAT_ROLES and found["kind"] != "diffusion"

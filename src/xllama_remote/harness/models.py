# SPDX-License-Identifier: MIT
"""What the harness knows about a model, from where, for any backend.

Each field of :class:`ModelProfile` is resolved independently, first match
wins, and its source is recorded:

1. ``override`` — ``[models."<id>"]`` in config.toml;
2. ``backend`` — what the server reports, preferring the context actually
   loaded over the trained one: llama.cpp ``/props``, vLLM ``max_model_len``,
   Ollama ``/api/show``, LM Studio / OpenRouter fields in ``/v1/models``;
3. ``models.dev`` — the shared open database (cached 24 h; opt out with
   ``[models] database = false`` or ``XLR_OFFLINE=1``);
4. ``xllama`` — the xllama catalogue adapter (``api/catalog.py``), only for
   ``backend = xllama`` until its ``/v1/models`` carries the metadata. For a
   model trained on the console (xllama #1072) it is the entry of the
   catalogue model it was trained from, recorded as ``xllama (base ID)``;
5. ``default`` — conservative values.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx

from xllama_remote.api import catalog
from xllama_remote.api import config as cfgmod
from xllama_remote.api.atomic import replace_file
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import ConfigError, ContextBudgetError
from xllama_remote.api.sampling import Sampling
from xllama_remote.api.wire import trained_of
from xllama_remote.harness.context import reply_reserve
from xllama_remote.harness.environment import DEFAULT_PLACEMENT, PLACEMENTS, Placement

MODELS_DEV_URL = "https://models.dev/api.json"
CACHE_TTL_S = 24 * 3600
FIELDS = (
    "n_ctx",
    "tools",
    "reasoning",
    "languages",
    "max_tools",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "system_prompt",
    "display",
    "keep_reasoning",
    "tool_choice_required",
    "environment",
)
DEFAULTS: dict[str, Any] = {
    "n_ctx": 4096,
    "tools": True,
    "reasoning": False,
    "languages": None,
    "max_tools": 6,
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "repetition_penalty": None,
    "system_prompt": None,
    "display": None,
    "keep_reasoning": False,
    # Part of the API every OpenAI-compatible server implements; the layers
    # below set False where xlr knows it is ignored (ADR 0003, point 3).
    "tool_choice_required": True,
    # Where the turn's <environment_context> block goes (harness/environment):
    # chosen per model by `xlr model eval` (env-user against env-system).
    "environment": DEFAULT_PLACEMENT,
}
XLLAMA_DEFAULT_N_CTX = catalog.DEFAULT_N_CTX
# Reasoning models spend tokens thinking before the call or the answer.
MIN_REASONING_TOKENS = 512
# What one reply of a reasoning model may use at most, thinking included. The
# console decodes lfm25-8b-a1b at ~14 tok/s at 2k context and ~8 at 6k, so this
# is about two minutes; "the rest of n_ctx" was 6000 tokens and 7 minutes at
# n_ctx 8192. A larger --max-tokens raises it. The reasoning limit divides
# this same total on consoles that support it (xllama #680).
REASONING_REPLY_TOKENS = 1536
# Left free when a reply may use the rest of n_ctx: the token estimate is approximate.
BUDGET_MARGIN = 32


@dataclass(frozen=True)
class ModelProfile:
    id: str | None
    n_ctx: int
    tools: bool
    reasoning: bool
    languages: tuple[str, ...] | None
    max_tools: int
    temperature: float | None
    top_p: float | None
    top_k: int | None
    repetition_penalty: float | None
    system_prompt: str | None
    keep_reasoning: bool
    # The model's name as its server or catalogue gives it ("Gemma 4 E2B"),
    # told to the model so it does not guess its own identity.
    display: str | None = None
    # The server enforces tool_choice "required" for this model, so the agent
    # can run the turn protocol (ADR 0003, point 3).
    tool_choice_required: bool = True
    sources: dict[str, str] = field(default_factory=dict)
    # The server applies each model's own sampling to fields a request leaves
    # out (xllama model_sampling): then a request carries only overrides.
    server_sampling: bool = False
    # Where each turn's <environment_context> block goes for this model.
    environment: Placement = DEFAULT_PLACEMENT
    reasoning_budget: bool = False

    @property
    def sampling(self) -> Sampling:
        """The sampling a request carries.

        Where the server applies per-model values itself, only the user's
        ``[models."<id>"]`` overrides: the server's model and global values
        fill the rest, so one place (its manifest) holds them for every
        client. Elsewhere, every resolved value (overrides, models.dev, the
        catalogue fallback)."""
        values = {name: getattr(self, name) for name in SAMPLING_FIELDS}
        if self.server_sampling:
            values = {k: v for k, v in values.items() if self.sources.get(k) == "override"}
        return Sampling(**values)

    def with_overrides(self, **values: float | int) -> ModelProfile:
        """This profile with explicit sampling values, marked as overrides.

        The one way to set a value the user chose (``--temperature``, an
        eval arm): an override is sent on every backend, including one that
        applies its own model values (``server_sampling``), while a plain
        ``dataclasses.replace`` would change the value but not its source."""
        unknown = sorted(set(values) - set(SAMPLING_FIELDS))
        if unknown:
            raise ValueError(f"not sampling fields: {', '.join(unknown)}")
        missing = sorted(k for k, v in values.items() if v is None)
        if missing:
            raise ValueError(f"no value for: {', '.join(missing)}")
        changes: dict[str, Any] = {
            **values,
            "sources": {**self.sources, **dict.fromkeys(values, "override")},
        }
        return replace(self, **changes)

    def covers(self, language: str | None) -> bool | None:
        """Whether the model lists ``language`` (ISO 639-1); None if unknown."""
        if not language or self.languages is None:
            return None
        return language.lower() in self.languages

    def as_dict(self) -> dict[str, Any]:
        data = {name: getattr(self, name) for name in ("id", *FIELDS)}
        data["languages"] = list(self.languages) if self.languages else None
        data["sources"] = dict(self.sources)
        return data


# -- layer 2: backend probes ---------------------------------------------------


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def from_models_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Fields some servers put in their ``/v1/models`` entries."""
    found: dict[str, Any] = {}
    raw_meta = entry.get("meta")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    n_ctx = (
        _int(entry.get("n_ctx"))  # xllama (once exposed)
        or _int(entry.get("max_model_len"))  # vLLM
        or _int(entry.get("loaded_context_length"))  # LM Studio
        or _int(entry.get("context_length"))  # OpenRouter, LM Studio
        or _int(entry.get("max_context_length"))  # LM Studio v0
        or _int(meta.get("n_ctx"))
    )
    if n_ctx:
        found["n_ctx"] = n_ctx
    display = entry.get("display")  # xllama #572
    if isinstance(display, str) and display.strip():
        found["display"] = display.strip()
    found.update(_entry_sampling(entry))
    caps = entry.get("capabilities")
    params = entry.get("supported_parameters")
    tool_keys = {"tools", "tool_use", "trained_for_tool_use", "function_calling"}
    reasoning_keys = {"reasoning", "thinking", "include_reasoning"}
    if isinstance(caps, dict):
        # Explicit booleans (xllama #572, LM Studio): False means "not supported".
        for target, keys in (("tools", tool_keys), ("reasoning", reasoning_keys)):
            flags = [v for k, v in caps.items() if k in keys and isinstance(v, bool)]
            if flags:
                found[target] = any(flags)
        return found
    names: set[str] = set()
    if isinstance(caps, list):
        names |= {str(c) for c in caps}
    if isinstance(params, list):
        names |= {str(p) for p in params}
    if names:
        found["tools"] = bool(names & tool_keys)
        found["reasoning"] = bool(names & reasoning_keys)
    return found


SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "repetition_penalty")


def _entry_sampling(entry: dict[str, Any]) -> dict[str, Any]:
    """xllama's per-model ``sampling`` (v1.11): the values the server applies
    to a request that leaves them out, with ``_sampling_sources`` saying which
    come from the model's card ("model") and which are global ("default")."""
    raw = entry.get("sampling")
    if not isinstance(raw, dict):
        return {}
    found: dict[str, Any] = {}
    for name in SAMPLING_FIELDS:
        value: Any = raw.get(name)
        if _number(value) and not (name == "top_k" and not float(value).is_integer()):
            found[name] = int(value) if name == "top_k" else float(value)
    origin = raw.get("source")
    if isinstance(origin, dict):
        found["_sampling_sources"] = {
            k: str(v) for k, v in origin.items() if k in found and isinstance(v, str)
        }
    return found


def server_applies_model_sampling(client: XllamaClient | None) -> bool:
    """The server fills a request's missing sampling fields with each model's
    own values (xllama ``/health`` ``capabilities.model_sampling``)."""
    if client is None:
        return False
    caps = client.server_info().get("capabilities")
    return isinstance(caps, dict) and caps.get("model_sampling") is True


def probe_llamacpp(client: XllamaClient) -> dict[str, Any]:
    """llama.cpp server: the context actually loaded, from ``/props``."""
    try:
        body = client.get_json("props", api=False)
    except Exception:
        return {}
    settings = body.get("default_generation_settings")
    n_ctx = _int(settings.get("n_ctx")) if isinstance(settings, dict) else None
    return {"n_ctx": n_ctx} if n_ctx else {}


def probe_ollama(client: XllamaClient, model_id: str) -> dict[str, Any]:
    """Ollama: capabilities from ``/api/show``; context = ``num_ctx`` if set."""
    try:
        body = client.post_json("api/show", {"model": model_id}, api=False)
    except Exception:
        return {}
    found: dict[str, Any] = {}
    caps = body.get("capabilities")
    if isinstance(caps, list):
        found["tools"] = "tools" in caps
        found["reasoning"] = "thinking" in caps
    params = body.get("parameters")
    if isinstance(params, str):
        for line in params.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "num_ctx" and parts[1].isdigit():
                found["n_ctx"] = int(parts[1])
    return found


# -- layer 3: models.dev -------------------------------------------------------


def _cache_path() -> Path:
    from platformdirs import user_cache_dir

    return Path(user_cache_dir("xlr", "gianlucamazza")) / "models.dev.json"


def _offline() -> bool:
    if os.environ.get("XLR_OFFLINE"):
        return True
    section = cfgmod.section("models")
    return section.get("database") is False


def load_models_dev(*, fetch: bool = True) -> dict[str, Any]:
    """The models.dev database, from the 24 h cache or the network."""
    path = _cache_path()
    if path.is_file() and time.time() - path.stat().st_mtime < CACHE_TTL_S:
        try:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return data
        except (OSError, ValueError):
            pass
    if not fetch or _offline():
        return {}
    try:
        response = httpx.get(MODELS_DEV_URL, timeout=10.0, follow_redirects=False)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError):
        return {}
    try:  # a cache: a run that cannot write it still has the data
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_file(path, json.dumps(data).encode("utf-8"), mode=0o644)
    except OSError:
        pass
    return data


def from_models_dev(model_id: str, database: dict[str, Any]) -> dict[str, Any]:
    """Look ``model_id`` up across providers (``org/model`` or bare id)."""
    wanted = {model_id.lower(), model_id.lower().split("/")[-1]}
    for provider in database.values():
        models = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(models, dict):
            continue
        for key, entry in models.items():
            if not isinstance(entry, dict) or key.lower() not in wanted:
                continue
            found: dict[str, Any] = {}
            limit = entry.get("limit")
            if isinstance(limit, dict) and _int(limit.get("context")):
                found["n_ctx"] = limit["context"]
            if isinstance(entry.get("tool_call"), bool):
                found["tools"] = entry["tool_call"]
            if isinstance(entry.get("reasoning"), bool):
                found["reasoning"] = entry["reasoning"]
            if isinstance(entry.get("name"), str) and entry["name"].strip():
                found["display"] = entry["name"].strip()
            return found
    return {}


# -- layer 4: xllama catalogue adapter -----------------------------------------


def _xllama_required(entry: dict[str, Any]) -> dict[str, Any]:
    """xllama enforces ``required`` wherever it accepts a model's tool
    proposals (#563: the reply starts with the call), and says so per model in
    ``/v1/models`` capabilities (#572). ``/health`` capabilities are
    build-wide, so they do not say it for a model."""
    caps = entry.get("capabilities")
    if isinstance(caps, dict) and isinstance(caps.get("tools"), bool):
        return {"tool_choice_required": caps["tools"]}
    return {}


def backend_refuses_tools(prof: ModelProfile) -> bool:
    """The backend itself reports that the model cannot call tools (xllama's
    per-model ``capabilities.tools``): a request with tools can only fail, so
    a turn offers none. A default or database "no" is a guess and does not
    count; a ``[models."<id>"] tools = true`` override wins."""
    return not prof.tools and prof.sources.get("tools") == "backend"


def from_xllama_catalogue(model_id: str) -> dict[str, Any]:
    entry = catalog.entry(model_id)
    # A server without per-model capabilities: its age says nothing about
    # whether it enforces "required", so the protocol stays off.
    found: dict[str, Any] = {"n_ctx": catalog.n_ctx(model_id), "tool_choice_required": False}
    if entry is None:
        return found
    found.update(tools=entry.tools, reasoning=entry.reasoning, display=entry.display)
    if entry.environment is not None:
        found["environment"] = entry.environment
    if entry.languages:
        found["languages"] = entry.languages
    for name in ("temperature", "top_p", "top_k", "repetition_penalty"):
        if getattr(entry, name) is not None:
            found[name] = getattr(entry, name)
    return found


def _xllama_layer(model_id: str, entry: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """The catalogue layer: the model's own entry, or for a model trained on
    the console (xllama #1072) the entry of its base. The trained model is
    the base's weights retrained, so what the server does not report about it
    (an older field, a value it leaves out) is the base's; the source says so.
    A trained model without a known base gets its own id's (usually nothing)."""
    trained = trained_of(entry or {})
    if trained is not None and trained.base and catalog.entry(trained.base) is not None:
        found = from_xllama_catalogue(trained.base)
        # The base's name is not this model's: the system prompt names the
        # model from its profile, and a trained model is not its base.
        found.pop("display", None)
        return f"xllama (base {trained.base})", found
    return "xllama", from_xllama_catalogue(model_id)


# -- resolution ----------------------------------------------------------------


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_CHECKS: dict[str, tuple[str, Any]] = {
    "n_ctx": (
        "a whole number >= 256",
        lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 256,
    ),
    "max_tools": (
        "a whole number >= 1",
        lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1,
    ),
    "tools": ("true or false", lambda v: isinstance(v, bool)),
    "reasoning": ("true or false", lambda v: isinstance(v, bool)),
    "keep_reasoning": ("true or false", lambda v: isinstance(v, bool)),
    "tool_choice_required": ("true or false", lambda v: isinstance(v, bool)),
    "languages": (
        'a list of language codes, e.g. ["en", "it"]',
        lambda v: isinstance(v, list) and all(isinstance(x, str) and x for x in v),
    ),
    "temperature": ("a number from 0 to 2", lambda v: _number(v) and 0 <= v <= 2),
    "top_p": ("a number from 0 to 1", lambda v: _number(v) and 0 <= v <= 1),
    "top_k": (
        "a whole number >= 0",
        lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0,
    ),
    "repetition_penalty": ("a number from 0 to 2", lambda v: _number(v) and 0 <= v <= 2),
    "system_prompt": ("a non-empty string", lambda v: isinstance(v, str) and bool(v.strip())),
    "display": ("a non-empty string", lambda v: isinstance(v, str) and bool(v.strip())),
    "environment": ('"user", "system" or "off"', lambda v: v in PLACEMENTS),
}


def _float(value: Any) -> float | None:
    return float(value) if value is not None else None


def check_overrides(model_id: str | None, raw: dict[str, Any]) -> dict[str, Any]:
    """``[models."<id>"]`` values, type-checked: a typo or a wrong type is an
    error, not a silent fallback (``tools = "false"`` used to mean true)."""
    where = f'[models."{model_id}"]'
    for key, value in raw.items():
        if key not in _CHECKS:
            raise ConfigError(f"{where} has no setting {key!r}; known: {', '.join(FIELDS)}.")
        want, ok = _CHECKS[key]
        if not ok(value):
            raise ConfigError(f"{where} {key} must be {want}, not {value!r}.")
    return dict(raw)


def resolve(
    model_id: str | None,
    *,
    backend: str,
    client: XllamaClient | None = None,
    entry: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
    database: dict[str, Any] | None = None,
) -> ModelProfile:
    """Build the profile for ``model_id`` from all layers (see module doc)."""
    layers: list[tuple[str, dict[str, Any]]] = []
    raw = overrides if overrides is not None else cfgmod.model_overrides(model_id)
    layers.append(("override", check_overrides(model_id, raw)))
    probed: dict[str, Any] = {}
    if entry:
        probed.update(from_models_entry(entry))
        if client is not None and "meta" in entry:  # llama.cpp server signature
            probed.update(probe_llamacpp(client))
        if client is not None and model_id and entry.get("owned_by") in ("library", "ollama"):
            probed.update(probe_ollama(client, model_id))
            # Its OpenAI layer accepts tool_choice and ignores it.
            probed["tool_choice_required"] = False
        if backend == "xllama":
            probed.update(_xllama_required(entry))
    entry_sources = probed.pop("_sampling_sources", {})
    layers.append(("backend", probed))
    if model_id and backend != "xllama":
        db = database if database is not None else load_models_dev()
        layers.append(("models.dev", from_models_dev(model_id, db)))
    if model_id and backend == "xllama":
        layers.append(_xllama_layer(model_id, entry))
    defaults = dict(DEFAULTS)
    if backend == "xllama":
        defaults["n_ctx"] = XLLAMA_DEFAULT_N_CTX
    layers.append(("default", defaults))

    values: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for name in FIELDS:
        for source, layer in layers:
            if name in layer and layer[name] is not None:
                values[name] = layer[name]
                sources[name] = source
                break
        else:
            values[name] = DEFAULTS[name]
            sources[name] = "default"
    # Say where the server's sampling value comes from: its model card or global.
    for name, origin in entry_sources.items():
        if sources.get(name) == "backend":
            sources[name] = f"backend ({origin})"
    languages = values["languages"]
    caps = (entry or {}).get("capabilities")
    server = client.server_info().get("capabilities") if backend == "xllama" and client else None
    return ModelProfile(
        reasoning_budget=bool(values["reasoning"])
        and isinstance(caps, dict)
        and caps.get("reasoning_budget") is True
        and isinstance(server, dict)
        and server.get("reasoning_budget") is True,
        id=model_id,
        n_ctx=int(values["n_ctx"]),
        tools=bool(values["tools"]),
        reasoning=bool(values["reasoning"]),
        languages=tuple(str(x).lower() for x in languages) if languages else None,
        max_tools=int(values["max_tools"]),
        temperature=_float(values["temperature"]),
        top_p=_float(values["top_p"]),
        top_k=int(values["top_k"]) if values["top_k"] is not None else None,
        repetition_penalty=_float(values["repetition_penalty"]),
        system_prompt=values["system_prompt"],
        keep_reasoning=bool(values["keep_reasoning"]),
        display=values["display"],
        tool_choice_required=bool(values["tool_choice_required"]),
        sources=sources,
        server_sampling=backend == "xllama" and server_applies_model_sampling(client),
        environment=values["environment"],
    )


def reply_budget(requested: int, profile: ModelProfile | None) -> int:
    """The reply budget history is fitted around: the same rule on every path."""
    if profile is not None and profile.reasoning:
        return max(requested, MIN_REASONING_TOKENS)
    return requested


def thinking_limit(total: int, enabled: bool) -> int | None:
    """Reserve up to 512 tokens for the closing tag and reply within the fitted total."""
    if not enabled or total < 2:
        return None
    return min(32768, total - min(512, (total + 1) // 2))


def request_budget(
    max_tokens: int,
    *,
    reasoning: bool,
    n_ctx: int,
    prompt_tokens: int,
    exact: bool = False,
    tools_tokens: int = 0,
) -> int:
    """``max_tokens`` to send for a prompt of ``prompt_tokens``.

    A reasoning model may use up to :data:`REASONING_REPLY_TOKENS` (or a
    larger ``max_tokens``): its thinking comes out of the same budget as the
    answer, and 512 cut lfm25-8b-a1b off inside ``<think>`` (656 prompt
    tokens, n_ctx 2048). Others get ``max_tokens``. Either way never more than
    the prompt leaves in ``n_ctx`` (less a ``BUDGET_MARGIN``).

    When the prompt leaves less than the server's reserve for ``max_tokens``
    (``reply_reserve``, the rule ``fit`` fits history to), the answer depends on
    the count. An ``exact`` one (grounded in the server's own ``prompt_tokens``)
    raises :class:`ContextBudgetError`, with ``param="tools"`` when dropping
    the tool schemas (``tools_tokens``) could make room. An estimate cannot
    refuse, since it runs 1.2–2x high: ``max_tokens`` is sent, and the server,
    which counts exactly, accepts it or answers ``context_length_exceeded``."""
    needed = reply_reserve(max_tokens)
    room = n_ctx - prompt_tokens
    if room < needed:
        if not exact:
            return max_tokens
        param = "tools" if tools_tokens >= needed - room else "messages"
        raise ContextBudgetError(prompt=prompt_tokens, n_ctx=n_ctx, needed=needed, param=param)
    want = max(max_tokens, REASONING_REPLY_TOKENS) if reasoning else max_tokens
    return min(want, room - BUDGET_MARGIN)


def empty_reply_note(max_tokens: int, *, reasoning: bool) -> str:
    """Why a reply that hit ``max_tokens`` has no text at all."""
    if reasoning:
        return (
            f"no answer: the model spent all {max_tokens} reply tokens reasoning. "
            "Ask for something shorter, /compact the history, or use a model with more context."
        )
    return f"no answer: the reply hit max_tokens ({max_tokens}) before any text."

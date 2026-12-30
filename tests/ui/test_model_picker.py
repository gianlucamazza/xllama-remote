# SPDX-License-Identifier: MIT
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import resolve
from xllama_remote.ui.model_picker import pick_model


class SmallTerminal(DummyOutput):
    def get_size(self) -> Size:
        return Size(rows=9, columns=80)


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ("\r", "model-5"),
        ("\x1b", None),
        ("\x1b[B" * 19 + "\r", "model-24"),
        ("special\r", "model-24"),
        ("zzz\r\x7f\x7f\x7f\r", "model-5"),
        ("model-25\r\x03", None),
    ],
)
def test_model_picker_keys(keys: str, expected: str | None) -> None:
    rows = [
        ModelChoice(f"model-{i}", "special" if i == 24 else None, i == 0, True, i != 25)
        for i in range(26)
    ]
    with create_pipe_input() as inp, create_app_session(input=inp, output=SmallTerminal()):
        inp.send_text(keys)
        chosen = pick_model(
            rows,
            current="model-5",
            profile_for=lambda name: resolve(name, backend="openai", database={}),
            color=False,
        )
    assert chosen == expected


def _captured(
    monkeypatch: pytest.MonkeyPatch, rows: list[ModelChoice], current: str
) -> tuple[dict[str, str], dict[str, str]]:
    """Each row's list label and details, as model_picker_layout builds them."""
    from xllama_remote.ui import model_picker

    labels: dict[str, str] = {}
    details: dict[str, str] = {}
    original = model_picker.picker_layout

    def capture(items, **kw):
        labels.update({row.id: kw["label"](row) for row in items})
        details.update({row.id: kw["details"](row) for row in items})
        return original(items, **kw)

    monkeypatch.setattr(model_picker, "picker_layout", capture)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        model_picker.model_picker_layout(rows, current, lambda _n: "ctx", lambda _c: None)
    return labels, details


def test_picker_rows_align_names_and_details_explain_marks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllama_remote.ui.model_picker import profile_summary

    rows = [
        ModelChoice("gemma4-e2b", "Gemma 4 E2B (GGUF · 2.45 GB)", False, True, True, True),
        ModelChoice("lfm25-350m", None, True, True, True),
        ModelChoice("qwen3-1.7b", "Qwen3 1.7B", False, True, False),
    ]
    labels, details = _captured(monkeypatch, rows, "gemma4-e2b")
    assert labels["gemma4-e2b"] == ("gemma4-e2b  chat · default  Gemma 4 E2B (GGUF · 2.45 GB)")
    assert labels["qwen3-1.7b"] == "qwen3-1.7b  not downloaded  Qwen3 1.7B"
    assert labels["lfm25-350m"] == "lfm25-350m  loaded"
    assert "Loads on the next reply (lfm25-350m is loaded now)" in details["gemma4-e2b"]
    assert "Default for new sessions" in details["gemma4-e2b"]
    assert "Loads on the next reply" not in details["lfm25-350m"]
    assert "xlr model pull qwen3-1.7b" in details["qwen3-1.7b"]

    prof = resolve("lfm25-8b-a1b", backend="xllama", database={})
    assert profile_summary(prof).startswith(f"Context {prof.n_ctx} tokens")


def test_plain_model_list_is_ordered_and_marks_the_default() -> None:
    import io

    from tests.conftest import BASE_URL

    from xllama_remote.api.client import XllamaClient
    from xllama_remote.api.wire import ModelInfo
    from xllama_remote.ui.repl import Repl, ReplState

    out = io.StringIO()
    with XllamaClient(BASE_URL) as client:
        repl = Repl(
            client,
            ReplState(model="chat"),
            out=out,
            err=io.StringIO(),
            session=None,
            agent_factory=lambda _: pytest.fail("unexpected inference"),
        )
        repl.list_models = lambda: [ModelInfo("b"), ModelInfo("a", active=True), ModelInfo("chat")]
        repl.default_model = lambda: "b"
        repl.process_line("/model")
    assert out.getvalue().splitlines() == [
        "chat  chat",
        "b     default",
        "a     loaded",
    ]


def test_details_say_the_download_size_and_where_sampling_comes_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllama_remote.harness.model_choice import download_size
    from xllama_remote.ui.model_picker import profile_summary

    assert download_size(2_450_000_000) == "about 2.5 GB"
    assert download_size(350_000_000) == "about 350 MB"
    assert download_size(0) == ""
    entry = {
        "id": "m",
        "sampling": {
            "temperature": 0.1,
            "top_k": 50,
            "source": {"temperature": "model", "top_k": "default"},
        },
    }
    prof = resolve("m", backend="xllama", entry=entry, overrides={}, database={})
    text = profile_summary(prof)
    assert "temperature 0.1 (model card)" in text and "top_k 50 (server default)" in text
    rows = [
        ModelChoice("pull-me", "Pull Me", False, True, False, size_bytes=1_540_000_000),
        ModelChoice("blocked", "Blocked", False, True, False, pullable=False),
    ]
    _labels, details = _captured(monkeypatch, rows, "pull-me")
    assert "xlr model pull pull-me (about 1.5 GB)" in details["pull-me"]
    assert "Cannot be downloaded now" in details["blocked"]


def test_details_say_a_value_comes_from_a_trained_models_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """xllama #1072: a trained model's catalogue facts are its base's."""
    from xllama_remote.ui.model_picker import profile_summary

    entry = {
        "id": "personalized",
        "origin": "trained",
        "trained": {"base": "lfm25-350m"},
    }
    prof = resolve("personalized", backend="xllama", entry=entry, overrides={}, database={})
    assert "temperature 0.1 (xlr catalogue, base lfm25-350m)" in profile_summary(prof)
    rows = [
        ModelChoice(
            "personalized",
            "Personalized",
            True,
            True,
            True,
            origin="trained",
            trained_from="lfm25-350m",
        )
    ]
    labels, details = _captured(monkeypatch, rows, "personalized")
    assert labels["personalized"] == (
        "personalized  chat · loaded · trained  Personalized · base lfm25-350m"
    )
    assert "[trained from lfm25-350m]" in details["personalized"]


def test_details_show_what_the_catalogue_measured_and_the_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The highlighted row's details carry the catalogue facts (xllama #1064)."""
    from xllama_remote.api.wire import Measured

    measured = Measured(98.3, 311, "xbox-series-s", 371.6)
    rows = [
        ModelChoice(
            "lfm25-350m",
            "LFM2.5 350M",
            True,
            True,
            True,
            size_bytes=219312832,
            kind="gguf",
            recommended=True,
            measured=measured,
        ),
        ModelChoice(
            "lfm2-2.6b",
            "LFM2 2.6B",
            False,
            True,
            False,
            size_bytes=1_560_000_000,
            kind="gguf",
            measured=Measured(18.1, 1629, "xbox-series-s", 58.0),
        ),
    ]
    labels, details = _captured(monkeypatch, rows, "lfm25-350m")
    here = details["lfm25-350m"]
    assert "Series S: 98.3 tok/s decode · 371.6 tok/s prefill · peak 311 MiB" in here
    assert "Format: GGUF (llama.cpp) · about 219 MB" in here
    assert "Recommended by the console's catalogue" in here
    assert "Recommended to start" in labels["lfm25-350m"]
    pull = details["lfm2-2.6b"]
    assert "Series S: 18.1 tok/s decode · 58.0 tok/s prefill · peak 1629 MiB" in pull
    assert pull.endswith("Download: xlr model pull lfm2-2.6b (about 1.6 GB)")


CATALOGUE = [
    ModelChoice("lfm25-350m", "LFM2.5 350M (GGUF · CPU)", True, True, True, tools=True),
    ModelChoice(
        "lfm25-8b-a1b", "LFM2.5 8B (GGUF · CPU)", False, True, True, tools=True, reasoning=True
    ),
    ModelChoice("smollm2-360m", "SmolLM2 360M (GPU fp16)", False, True, True, tools=False),
    ModelChoice("lfm3-1.7b", "LFM3 1.7B (GGUF · CPU)", False, True, False, reasoning=True),
]


def _pick(keys: str) -> str | None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text(keys)
        return pick_model(
            CATALOGUE,
            current="lfm25-350m",
            profile_for=lambda name: resolve(name, backend="openai", database={}),
            color=False,
        )


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ("reasoning\r", "lfm25-8b-a1b"),  # what the row shows filters: abilities
        ("gpu\r", "smollm2-360m"),  # and the backend's name
        ("loaded\r", "lfm25-350m"),  # and the status
        ("tools !no\x1b[B\r", "lfm25-8b-a1b"),
        ("\t\x1b[B\r", "lfm25-8b-a1b"),  # On console: not lfm3, not downloaded
        ("\t\t\t\t\r", "lfm25-8b-a1b"),  # Reasoning: lfm3 cannot be picked, 8B can
    ],
)
def test_model_picker_filters_on_what_rows_show_and_on_categories(keys: str, expected: str) -> None:
    assert _pick(keys) == expected


def test_categories_come_from_what_the_backend_reports() -> None:
    from xllama_remote.harness.model_choice import facets, section

    counts = {name: sum(1 for row in CATALOGUE if test(row)) for name, test in facets()}
    assert counts == {"On console": 3, "To download": 1, "Tools": 2, "Reasoning": 2, "Trained": 0}
    assert [section(row) for row in CATALOGUE] == ["", "", "", "To download"]

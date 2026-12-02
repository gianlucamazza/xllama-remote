"""Where each turn's <environment_context> block goes is a property of the
model, chosen by `xlr model eval` (env-user against env-system), not one
placement for every model (a 350M model read the user-message block as a
request and looked for a file named after it)."""

from __future__ import annotations

from pathlib import Path

import pytest

from xllama_remote.api import catalog
from xllama_remote.api.errors import ConfigError
from xllama_remote.harness import environment, models
from xllama_remote.harness.runtime import ConversationState
from xllama_remote.harness.turn import chat_turn


def test_the_default_is_the_harness_default_and_an_override_wins() -> None:
    prof = models.resolve("x", backend="openai", overrides={}, database={})
    assert prof.environment == environment.DEFAULT_PLACEMENT
    assert prof.sources["environment"] == "default"
    chosen = models.resolve("x", backend="openai", overrides={"environment": "system"}, database={})
    assert chosen.environment == "system" and chosen.sources["environment"] == "override"
    with pytest.raises(ConfigError, match='"user", "system" or "off"'):
        models.resolve("x", backend="openai", overrides={"environment": "top"}, database={})


def test_a_catalogue_entry_carries_the_placement_its_eval_chose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        catalog.CATALOG, "probe-model", catalog.CatalogEntry("Probe", "gguf", environment="system")
    )
    prof = models.resolve("probe-model", backend="xllama", entry=None, overrides={}, database={})
    assert prof.environment == "system" and prof.sources["environment"] == "xllama"


def test_the_runtime_applies_it_to_plain_chat(tmp_path: Path) -> None:
    import io

    from xllama_remote.ui.repl import Repl

    st = ConversationState(model="m", tools="none")
    assert st.environment == environment.DEFAULT_PLACEMENT
    repl = Repl(
        None,
        st,
        session=None,
        agent_factory=lambda s: None,
        input_fn=lambda _p: "/exit",
        out=io.StringIO(),
        err=io.StringIO(),
    )
    prof = models.resolve("m", backend="openai", overrides={"environment": "system"}, database={})
    repl.apply_profile(prof)  # the one rule at startup and on /model
    assert st.environment == "system"
    built, added = chat_turn([], "ciao", language=None, placement=st.environment)
    # In the system message, not a user message before "ciao".
    assert [m["role"] for m in added] == ["user"] and added[0]["content"] == "ciao"
    assert environment.TAG in built[0]["content"]
    user_first, _ = chat_turn([], "ciao", language=None, placement="user")
    assert environment.is_block(user_first[1])


def test_the_agent_block_keeps_the_folder_and_a_git_sentence(tmp_path: Path) -> None:
    outside = environment.block(tmp_path)
    assert f"<cwd>{tmp_path}</cwd>" in outside
    assert f"<git>{environment.GIT_OUTSIDE}</git>" in outside
    (tmp_path / ".git").mkdir()
    inside = environment.block(tmp_path / "sub")
    assert f"<git>{environment.GIT_INSIDE}</git>" in inside
    assert ">no<" not in outside and ">yes<" not in inside  # never a bare word


def test_the_agent_gets_the_models_placement(tmp_path: Path) -> None:
    from tests.conftest import BASE_URL
    from xllama_remote.api.client import XllamaClient
    from xllama_remote.cli.agent import make_agent

    prof = models.resolve("m", backend="openai", overrides={"environment": "system"}, database={})
    agent = make_agent(
        XllamaClient(BASE_URL), model="m", tools="read", cwd=tmp_path, mode="default", profile=prof
    )
    assert agent.environment == "system"
    plain = make_agent(
        XllamaClient(BASE_URL), model="m", tools="read", cwd=tmp_path, mode="default"
    )
    assert plain.environment == environment.DEFAULT_PLACEMENT


def test_lfm25_350m_puts_the_block_in_the_system_message() -> None:
    """Chosen by suite v1 on Series S (see harness/environment.py)."""
    prof = models.resolve("lfm25-350m", backend="xllama", entry=None, overrides={}, database={})
    assert prof.environment == "system" and prof.sources["environment"] == "xllama"
    other = models.resolve(
        "lfm25-1.2b-instruct", backend="xllama", entry=None, overrides={}, database={}
    )
    assert other.environment == environment.DEFAULT_PLACEMENT

# SPDX-License-Identifier: MIT
"""The workflows run the installed-package smoke and keep their supply-chain rules."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
PINNED = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}\b")
SMOKE = "scripts/smoke_installed.sh"


def _lines(name: str) -> list[str]:
    return (WORKFLOWS / name).read_text(encoding="utf-8").splitlines()


def _job(name: str, job: str) -> list[str]:
    """The lines of one job: from its ``  job:`` key to the next key at that depth."""
    lines = _lines(name)
    start = lines.index(f"  {job}:")
    block: list[str] = []
    for line in lines[start + 1 :]:
        if re.match(r" {0,2}\S", line):
            break
        block.append(line)
    return block


def _index(block: list[str], text: str) -> int:
    found = [i for i, line in enumerate(block) if text in line]
    assert len(found) == 1, f"{text!r} is on {len(found)} lines, expected one"
    return found[0]


def test_workflows_pin_actions_by_sha() -> None:
    for name in ("ci.yml", "release.yml"):
        uses = [
            line.split("uses:", 1)[1].strip()
            for line in _lines(name)
            if re.match(r"\s*(- )?uses:", line)
        ]
        assert uses, name
        for value in uses:
            assert PINNED.match(value), f"{name}: {value} is not pinned by a full commit SHA"


def test_id_token_only_on_publish() -> None:
    release = _lines("release.yml")
    assert sum("id-token" in line for line in release) == 1
    assert sum("id-token: write" in line for line in _job("release.yml", "publish")) == 1
    assert not any("id-token" in line for line in _lines("ci.yml"))


def test_release_smoke_is_its_own_job_and_gates_publish() -> None:
    build = _job("release.yml", "build")
    smoke = _job("release.yml", "smoke")
    publish = _job("release.yml", "publish")
    # The job that produces the publish artifact runs no smoke.
    assert not any(SMOKE in line for line in build)
    _index(build, "actions/upload-artifact")
    # The smoke job runs the script on the built artifact, read-only.
    assert "    needs: build" in smoke
    assert _index(smoke, "actions/download-artifact") < _index(smoke, f"{SMOKE} dist")
    assert _index(smoke, "    permissions:") + 1 == _index(smoke, "contents: read")
    assert sum(line.strip().startswith("contents:") for line in smoke) == 1
    assert not any("id-token" in line or "write" in line for line in smoke)
    assert "persist-credentials: false" in "\n".join(smoke)
    # Publish waits for both; id-token stays on publish only.
    assert "    needs: [build, smoke]" in publish
    assert sum("id-token" in line for line in _lines("release.yml")) == 1
    assert sum("id-token: write" in line for line in publish) == 1


def test_ci_lint_job_runs_the_smoke() -> None:
    lint = _job("ci.yml", "lint")
    assert _index(lint, "uv build") < _index(lint, f"{SMOKE} dist")

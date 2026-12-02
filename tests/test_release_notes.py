# SPDX-License-Identifier: MIT
"""The GitHub Release notes are the version's CHANGELOG section."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("release_notes", ROOT / "scripts/release_notes.py")
assert _SPEC is not None and _SPEC.loader is not None
release_notes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(release_notes)

LOG = """# Changelog

## [Unreleased]

## [1.2.0] - 2026-12-02

Since v1.1.0: a thing.

### Added

- **A thing.**

## [1.1.0] - 2026-12-01

Old.
"""


def test_a_version_section_is_its_body_up_to_the_next_version() -> None:
    body = release_notes.section(LOG, "1.2.0")
    assert body is not None and body.startswith("Since v1.1.0") and "## [1.1.0]" not in body
    assert release_notes.section(LOG, "1.1.0") == "Old."
    assert release_notes.section(LOG, "9.9.9") is None
    assert release_notes.section(LOG, "Unreleased") is None  # empty: never published
    labelled = "## [0.1.0] scaffold\n\n- First.\n"
    assert release_notes.section(labelled, "0.1.0") == "- First."
    assert release_notes.section("## [0.1.00]\n\nx\n", "0.1.0") is None


def test_the_cli_refuses_a_missing_section(tmp_path: Path, capsys: object) -> None:
    log = tmp_path / "CHANGELOG.md"
    log.write_text(LOG, encoding="utf-8")
    assert release_notes.main(["x", "v1.2.0", str(log)]) == 0
    assert release_notes.main(["x", "3.0.0", str(log)]) == 1


def test_every_released_version_in_the_changelog_has_notes() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    versions = re.findall(r"^## \[(\d+\.\d+\.\d+)\]", text, re.M)
    assert versions
    for version in versions:
        assert release_notes.section(text, version), version

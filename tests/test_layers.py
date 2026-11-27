# SPDX-License-Identifier: MIT
"""The package layers (ADR 0002): api → harness → {ui, daemon} → cli.

Every import is checked, top-level and inside functions, so a lazy import
cannot slip a dependency in the wrong direction."""

from __future__ import annotations

import ast
from pathlib import Path

import xllama_remote

ROOT = Path(xllama_remote.__file__).parent
ALLOWED: dict[str, set[str]] = {
    "api": {"api"},
    "harness": {"api", "harness"},
    "ui": {"api", "harness", "ui"},
    "daemon": {"api", "harness", "daemon"},
    "cli": {"api", "harness", "ui", "daemon", "cli"},
}


def _imported_layers(path: Path) -> set[str]:
    layers: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text("utf-8"), filename=str(path))):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        for name in names:
            parts = name.split(".")
            if parts[0] == "xllama_remote" and len(parts) > 1 and parts[1] in ALLOWED:
                layers.add(parts[1])
    return layers


def test_every_layer_is_known() -> None:
    packages = {p.name for p in ROOT.iterdir() if (p / "__init__.py").exists()}
    assert packages == set(ALLOWED), "add the new package to ALLOWED with its layer"


def test_no_import_goes_against_the_layers() -> None:
    wrong = []
    for layer, allowed in ALLOWED.items():
        for path in sorted((ROOT / layer).rglob("*.py")):
            for imported in sorted(_imported_layers(path) - allowed):
                wrong.append(f"{path.relative_to(ROOT)} imports xllama_remote.{imported}")
    assert not wrong, "\n".join(wrong)


def test_the_package_never_imports_the_tests() -> None:
    """``tests/fakes`` is for tests and development; the shipped package
    must work without it (it is not in the wheel)."""
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text("utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom) and node.level == 0
                else []
            )
            assert not any(n == "tests" or n.startswith("tests.") for n in names), path

# SPDX-License-Identifier: MIT
"""The web client branches on error codes by value: each one must exist."""

from __future__ import annotations

import re
from pathlib import Path

from xllama_remote.daemon import codes

APP_JS = Path(codes.__file__).parent / "static" / "app.js"


def test_every_code_the_web_client_checks_is_defined() -> None:
    used = set(re.findall(r'code [!=]== "([a-z_]+)"', APP_JS.read_text(encoding="utf-8")))
    defined = {value for name, value in vars(codes).items() if name.isupper()}
    assert used and used <= defined

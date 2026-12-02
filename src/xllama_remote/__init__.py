"""Thin remote CLI for the xllama LAN API."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("xllama-remote")
except PackageNotFoundError:  # pragma: no cover - editable/uninstalled fallback
    __version__ = "0.12.1"

__all__ = ["__version__"]

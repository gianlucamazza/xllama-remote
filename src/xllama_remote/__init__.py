"""Remote CLI, agent harness, local daemon and web client for the xllama LAN API."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("xllama-remote")
except PackageNotFoundError:  # pragma: no cover - editable/uninstalled fallback
    __version__ = "0.16.0"

__all__ = ["__version__"]

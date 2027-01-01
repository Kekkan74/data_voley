"""
data_voley — Advanced Volleyball Spatial & Tactical Analytics Engine.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tomllib


def _resolve_version() -> str:
    """Read package version from installed metadata, falling back to pyproject.toml."""
    try:
        return version("data_voley")
    except PackageNotFoundError:
        pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
        if pyproject_path.is_file():
            with pyproject_path.open("rb") as fh:
                data = tomllib.load(fh)
            return str(data.get("project", {}).get("version", "0.1.0"))
        return "0.1.0"


__version__ = _resolve_version()
__author__ = "Adrián (Kekkan74)"

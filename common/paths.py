"""Project path helpers.

All relative paths in this project resolve against the repository root, which is
the parent directory of this ``common`` package.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["ensure_dir", "project_root"]


def project_root() -> Path:
    """Return the absolute path of the repository root."""
    return Path(__file__).resolve().parent.parent


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (including parents) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path

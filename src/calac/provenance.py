"""Which code made an output: package version and git commit."""

from __future__ import annotations

import os
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def code_version() -> tuple[str, str]:
    """Package version of calac-tools and, from a git checkout, the commit id.

    Returns
    -------
    tuple of str
        ``(version, commit)``; ``"not installed"`` or ``"unknown"`` when not
        available. The commit ends in ``-dirty`` if the checkout has changes.
    """
    try:
        v = version("calac-tools")
    except PackageNotFoundError:
        v = "not installed"
    try:
        commit = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return v, commit


def relative_path(path: str | Path, base: str | Path) -> str:
    """``path`` relative to the folder ``base``.

    A report written into ``base`` then names its inputs without an absolute
    path, and stays valid when the data tree moves as a whole.

    Parameters
    ----------
    path
        File or folder to name.
    base
        Folder the report is in.

    Returns
    -------
    str
        The relative path.
    """
    return os.path.relpath(Path(path).resolve(), Path(base).resolve())

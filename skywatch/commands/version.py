"""`skywatch version`: package version and, when run from a git checkout, the commit."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def _commit() -> str | None:
    root = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],  # noqa: S603, S607
                             capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def run(a: argparse.Namespace) -> int:
    from .. import __version__
    c = _commit()
    print(f"skywatch {__version__}" + (f" ({c})" if c else ""))
    return 0


def register(sub) -> None:
    p = sub.add_parser("version", help="print the version (and git commit when available)")
    p.set_defaults(fn=run)

"""Append-only JSON-lines files that survive a power cut.

A crash can leave half a line at the end of a log. That line is lost, but it must not stop the next
start or swallow the entry written after it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every readable object in the file; damaged lines are skipped."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            d = json.loads(line) if line.strip() else None
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def append_jsonl(path: Path, entry: dict[str, Any]) -> None:
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "ab") as f:
        size = os.fstat(fd).st_size
        lead = b"\n" if size and os.pread(fd, 1, size - 1) != b"\n" else b""   # after a torn line
        f.write(lead + json.dumps(entry).encode() + b"\n")

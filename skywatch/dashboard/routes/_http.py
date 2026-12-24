"""Request parsing shared by the route modules."""

from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException, Request


async def read_json(req: Request, limit: int = 30_000_000) -> dict[str, Any]:
    raw = await req.body()
    if len(raw) > limit:
        raise HTTPException(413, "request too large")
    try:
        b = json.loads(raw)
    except (ValueError, RecursionError):
        raise HTTPException(400, "invalid JSON") from None
    if not isinstance(b, dict):
        raise HTTPException(400, "expected a JSON object")
    return b


def opt_text(b: dict[str, Any], key: str, max_len: int) -> str | None:
    v = b.get(key)
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if not isinstance(v, str) or len(v) > max_len:
        raise HTTPException(400, f"'{key}' must be a string of at most {max_len} characters")
    return v.strip()


def text(b: dict[str, Any], key: str, max_len: int) -> str:
    v = opt_text(b, key, max_len)
    if v is None:
        raise HTTPException(400, f"'{key}' is required")
    return v

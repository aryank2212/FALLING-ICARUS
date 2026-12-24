"""`GET /api/autoinvest`: live auto-investigation queue status (dashboard/autoinvest.py)."""

from __future__ import annotations

from typing import Any

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    @app.get("/api/autoinvest")
    def status() -> dict[str, Any]:
        return ctx.state.auto.status()

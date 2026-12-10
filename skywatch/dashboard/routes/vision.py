"""`GET /api/vision`: keyframe detections and cross-modal checks for live node events."""

from __future__ import annotations

from typing import Any

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    @app.get("/api/vision")
    def vision() -> list[dict[str, Any]]:
        with ctx.state.lock:
            return list(ctx.state.vision.values())[-200:]

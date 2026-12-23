"""`GET /api/alerts/status` and `POST /api/alerts/test` (alert webhooks, see skywatch/alerts.py)."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    def alerter() -> Any:
        return ctx.state.alerter

    @app.get("/api/alerts/status")
    def status() -> dict[str, Any]:
        a = alerter()
        c = a.cfg
        return {"enabled": a.enabled, "channels": c.channels, "min_priority": c.min_priority,
                "max_per_hour": c.max_per_hour, "live_only": not c.replay, "include_location": c.include_location, "feed_down_minutes": c.feed_down_min,
                "alerted_incidents": len(a.sent)}

    @app.post("/api/alerts/test")
    def test() -> dict[str, Any]:
        a = alerter()
        if not a.enabled:
            raise HTTPException(400, "no alert channel configured (SKYWATCH_ALERT_NTFY, _SLACK, _DISCORD or _WEBHOOK)")
        with ctx.state.lock:
            incs = list(ctx.state.out.incidents)
        return a.send(incs[0], test=True) if incs else a.send_test()

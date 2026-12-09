"""Persisted history (storage.py): every incident ever raised, report versions, feedback, DB stats."""

from __future__ import annotations

from typing import Any

from fastapi import Query

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    store = ctx.state.store

    @app.get("/api/history/incidents")
    def history_incidents(status: str | None = Query(None, pattern="^(open|confirmed|rejected)$"),
                          limit: int = Query(200, ge=1, le=5000)) -> list[dict[str, Any]]:
        return store.incidents(status, limit)

    @app.get("/api/history/reports/{anchor}")
    def report_versions(anchor: str) -> list[dict[str, Any]]:
        return store.report_versions(anchor)

    @app.get("/api/history/feedback")
    def history_feedback(anchor: str | None = None) -> list[dict[str, Any]]:
        return store.feedback(anchor)

    @app.get("/api/db/stats")
    def db_stats() -> dict[str, Any]:
        return store.stats()

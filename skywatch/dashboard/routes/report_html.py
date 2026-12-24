"""`GET /api/reports/{incident_id}/export.html`: standalone HTML of the stored signed report."""

from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException
from fastapi.responses import HTMLResponse

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    from ...agent.html_report import render_html
    from ...agent.integrity import verify_report

    @app.get("/api/reports/{incident_id}/export.html", response_model=None)
    def export_html(incident_id: str) -> HTMLResponse:
        with ctx.state.lock:
            inc = ctx.incident(incident_id)
        p = ctx.state.report_path(inc.event_ids[0])
        if not p.exists():
            raise HTTPException(404, "no report yet; POST /api/investigate/{id}")
        rep = json.loads(p.read_text())
        v = ctx.state.report_path(inc.event_ids[0], "verdict.json")
        verdict = json.loads(v.read_text()).get("verdict") if v.exists() else None
        page = render_html(rep, verify_report(rep, [ctx.state.public_key_b64]), verdict)
        safe = "".join(c for c in incident_id if c.isalnum() or c in "-_")
        return HTMLResponse(page, headers={"Content-Disposition": f'attachment; filename="skywatch-{safe}.html"',
                                           "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})

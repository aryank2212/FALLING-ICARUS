"""Agent investigations, their signed reports, and analyst feedback."""

from __future__ import annotations

import json
import time
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from ...agent.brain import make_brain
from ...agent.integrity import key_id, verify_report
from ...fusion.feedback import suggest_unknown_threshold
from ..state import DECISION_ONLY
from . import RouteContext
from ._http import read_json


def register(app: Any, ctx: RouteContext) -> None:
    state = ctx.state

    @app.post("/api/investigate/{incident_id}")
    def investigate(incident_id: str, wait: float = 10.0) -> JSONResponse:
        """Answers 200 with the signed report if it is ready within ``wait`` seconds (at most 25, below any
        common proxy timeout), otherwise 202 with the job to follow at ``/api/jobs/{job_id}``."""
        with state.lock:
            inc = ctx.incident(incident_id)
        try:
            make_brain(ctx.brain_kind)   # a missing key is the caller's problem now, not a failed job later
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e
        job = state.jobs.wait(state.jobs.submit(inc), min(max(wait, 0.0), 25.0))
        if job["state"] == "failed":
            raise HTTPException(502, f"investigation failed: {job['error']}")
        if job["state"] != "done":
            return JSONResponse(job, status_code=202, headers={"Location": f"/api/jobs/{job['job_id']}"})
        return JSONResponse(json.loads(state.report_path(inc.event_ids[0]).read_text()))

    @app.get("/api/reports/{incident_id}", response_model=None)
    def get_report(incident_id: str, format: str = "json") -> JSONResponse | PlainTextResponse:
        with state.lock:
            inc = ctx.incident(incident_id)
        p = state.report_path(inc.event_ids[0], "md" if format == "md" else "json")
        if not p.exists():
            raise HTTPException(404, "no report yet; POST /api/investigate/{id}")
        if format == "md":
            return PlainTextResponse(p.read_text())
        d = json.loads(p.read_text())
        v = state.report_path(inc.event_ids[0], "verdict.json")
        # The analyst's decision is stored beside the signed report and merged only in this response view.
        d["analyst_verdict"] = json.loads(v.read_text()).get("verdict") if v.exists() else None
        return JSONResponse(d)

    @app.get("/api/reports/{incident_id}/verify")
    def verify_stored_report(incident_id: str) -> dict[str, Any]:
        with state.lock:
            inc = ctx.incident(incident_id)
        p = state.report_path(inc.event_ids[0])
        if not p.exists():
            raise HTTPException(404, "no report yet")
        res = verify_report(json.loads(p.read_text()), [state.public_key_b64])
        res["this_installation_key"] = key_id(state.signing_key.public_key())
        return res

    @app.post("/api/feedback")
    async def feedback(req: Request) -> dict[str, Any]:
        b = await read_json(req, 100_000)
        verdict = b.get("verdict")
        if verdict not in ("confirm", "reject", "annotate", "reopen"):
            raise HTTPException(400, "verdict must be confirm | reject | annotate | reopen")
        note = str(b.get("note", ""))[:2000]
        with state.lock:
            inc = ctx.incident(str(b.get("incident_id", "")))
            anchor = inc.event_ids[0]
            entry = state.feedback.add({"incident_id": inc.incident_id, "anchor": anchor, "verdict": verdict,
                                        "note": note, "label": str(b.get("label", ""))[:80],
                                        "p_unknown": inc.max_p_unknown, "acoustic_class": inc.acoustic_class,
                                        "params": {k: getattr(state.params, k) for k in DECISION_ONLY}})
            state.store.add_feedback(entry)
            if verdict in ("confirm", "reject"):
                state.status[anchor] = "confirmed" if verdict == "confirm" else "rejected"
            elif verdict == "reopen":   # undo: the log keeps both entries, the incident waits for review again
                state.status.pop(anchor, None)
            if note:
                state.notes.setdefault(anchor, []).append(note)
            state.refresh_derived(inc)
            if verdict == "reopen":
                state.report_path(anchor, "verdict.json").unlink(missing_ok=True)
            elif verdict != "annotate" and state.report_path(anchor).exists():
                # never edit the signed report: the human decision lives in a sidecar file
                state.report_path(anchor, "verdict.json").write_text(json.dumps(
                    {"verdict": verdict, "note": note, "at": time.time(), "incident_id": inc.incident_id}))
        return entry

    @app.get("/api/feedback/suggest")
    def suggest() -> dict[str, Any]:
        return suggest_unknown_threshold(state.feedback.entries(), state.params.unknown_threshold)

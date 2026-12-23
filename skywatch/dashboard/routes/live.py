"""Live mode and investigation jobs.

* ``GET /api/live/status``: feed coverage, events waiting for a final decision, and ``revision``, a counter that
  changes whenever there is something new to draw (the dashboard polls this instead of the whole state)
* ``GET /api/jobs`` and ``GET /api/jobs/{id}``: the investigation queue (dashboard/jobs.py)
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    st = ctx.state

    @app.get("/api/live/status")
    def live_status() -> dict[str, Any]:
        jobs = {k: v for k, v in st.jobs.status().items() if k != "recent"}
        with st.lock:
            if st.engine is None:
                return {"live": False, "revision": st.revision, "jobs": jobs}
            s = st.engine.status()
            return {**s, "revision": s["revision"] + st.revision, "jobs": jobs}

    @app.get("/api/jobs")
    def jobs() -> dict[str, Any]:
        return st.jobs.status()

    @app.get("/api/jobs/{job_id}")
    def job(job_id: int) -> dict[str, Any]:
        j = st.store.job(job_id)
        if j is None:
            raise HTTPException(404, "no such job")
        return j

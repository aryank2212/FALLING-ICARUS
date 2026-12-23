"""What the UI draws (`GET /api/state`) and replays with other parameters (`POST /api/fusion/rerun`)."""

from __future__ import annotations

import time
from dataclasses import fields
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from ...fusion.anomaly import build_incidents
from ...fusion.matcher import FusionParams
from ...pipeline import redecide, run_fusion
from ..state import DECISION_ONLY
from . import RouteContext
from ._http import read_json


def register(app: Any, ctx: RouteContext) -> None:
    state = ctx.state

    @app.get("/api/state")
    def get_state(hours: float | None = None) -> JSONResponse:
        if state.engine is not None:
            from ..live_ingest import live_state
            return JSONResponse(live_state(state, 2.0 if hours is None else hours))
        with state.lock:
            o = state.out
            reports = {p.stem for p in (state.data_dir / "reports").glob("*.json")}
            evs = [{**e.to_dict(), "truth": None} for e in state.world.events]  # never ship truth to the UI by default
            incidents = [{**i.to_dict(), "has_report": i.event_ids[0] in reports} for i in o.incidents]
            payload = {
                **o.to_dict(), "incidents": incidents, "events": evs,
                "tracks": [t.to_dict(max_points=80) for t in state.world.tracks],
                "t_range": [min((e.t_obs for e in state.world.events), default=time.time() - 3600),
                            max((e.t_obs for e in state.world.events), default=time.time())],
                "read_only": state.read_only, "decision_params": sorted(DECISION_ONLY),
                "synthetic": bool(getattr(state.world, "context", {}).get("synthetic")),
            }
        return JSONResponse(payload)

    @app.post("/api/fusion/rerun")
    async def rerun(req: Request) -> dict[str, Any]:
        body = await read_json(req, 100_000)
        allowed = {f.name for f in fields(FusionParams)}
        if state.engine is not None:
            from starlette.concurrency import run_in_threadpool

            from ..live_ingest import live_rerun
            return await run_in_threadpool(live_rerun, state, body, DECISION_ONLY)
        with state.lock:
            cur = state.out.params.to_dict()
            for k, v in body.items():
                if isinstance(cur.get(k), (bool, int, float)) and (not isinstance(v, (bool, int, float)) or not abs(v) < 1e12):
                    raise HTTPException(400, f"'{k}' must be a finite number")
            # only real changes count, so resending unchanged sliders keeps the instant path
            changes = {k: v for k, v in body.items() if k in allowed and not isinstance(cur.get(k), dict)
                       and v != cur.get(k)}
            p = FusionParams.from_dict({**state.out.params.to_dict(), **changes})
            t = time.perf_counter()
            if state.read_only:   # a what-if for this visitor; what everybody else sees stays as it is
                if not set(changes) <= DECISION_ONLY:
                    raise HTTPException(403, "the read-only demo previews decision thresholds only")
                ev, st = {e.event_id: e for e in state.world.events}, {s.node_id: s for s in state.out.stations}

                def summary(rs: list[Any]) -> dict[str, int]:
                    return {**{s: sum(r.status == s for r in rs) for s in ("matched", "unknown", "noise")},
                            "incidents": len(build_incidents(rs, ev, st))}
                new = redecide(state.out.scored, p)
                return {"mode": "preview", "ms": round((time.perf_counter() - t) * 1000, 1), "params": p.to_dict(),
                        "events": len(new), "counts": summary(new), "current": summary(state.out.results)}
            if set(changes) <= DECISION_ONLY and state.out.scored:
                p = p.with_weather(state.weather)
                state.out.results = redecide(state.out.scored, p)
                state.out.params = p
                mode = "decision-only"
            else:
                # an analyst's temperature/wind setting overrides the observed weather from here on
                wx = {k: changes[k] for k in ("temp_c", "wind_speed_mps", "wind_from_deg") if k in changes}
                if wx:
                    state.weather = {**(state.weather or {}), **wx, "source": "analyst override"}
                state.out = run_fusion(state.world.stations, state.world.tracks, state.world.events, p, weather=state.weather)
                mode = "full"
            state.params = p
            state.refresh_derived()
            return {"mode": mode, "ms": round((time.perf_counter() - t) * 1000, 1), "params": p.to_dict(),
                    "counts": {s: sum(r.status == s for r in state.out.results) for s in ("matched", "unknown", "noise")}}

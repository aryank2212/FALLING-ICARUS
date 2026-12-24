"""`POST /api/node/event`: signed events from sensor nodes (see ingest/node_protocol.py)."""

from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException, Request

from ...fusion.matcher import decide, score_event
from ...ingest.node_protocol import NodeRejected
from ..live_ingest import accept_live_event
from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    state = ctx.state

    @app.post("/api/node/event")
    async def node_event(req: Request) -> dict[str, Any]:
        raw = await req.body()
        if len(raw) > 128_000:
            raise HTTPException(413, "payload too large")
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            raise HTTPException(400, "invalid JSON") from None
        if state.engine is not None:
            from starlette.concurrency import run_in_threadpool
            return await run_in_threadpool(accept_live_event, state, payload, getattr(app.state, "vision_detector", None))
        with state.lock:
            try:
                ev, st = state.gateway.verify(payload)
            except NodeRejected as e:
                raise HTTPException(403, f"rejected: {e}") from e
            if st.node_id not in {s.node_id for s in state.out.stations}:
                state.world.stations.append(st)
                state.out.stations.append(st)
            state.world.events.append(ev)
            st_cal = next(s for s in state.out.stations if s.node_id == st.node_id)
            cands = score_event(ev, st_cal, state.world.tracks, state.params)
            r = decide(ev, cands, state.params)
            if ev.image_crop_b64:   # keyframe: gated detection and cross-modal check (perception/vision_link.py)
                from ...perception.vision_link import load_cameras, process_keyframe
                v = process_keyframe(ev, st_cal, state.world.events, state.world.tracks,
                                     load_cameras(state.data_dir / "cameras.json"), r.icao24, state.params.c,
                                     detector=getattr(app.state, "vision_detector", None))
                if v:
                    state.vision[ev.event_id] = v
                    cm = v.get("crossmodal")
                    if isinstance(cm, dict) and not cm.get("consistent"):
                        r.notes.append("camera disagrees with the matched aircraft: " + "; ".join(cm.get("reasons", [])))
                ev.image_crop_b64 = None   # keyframes are not kept in memory or written to the database
            state.out.scored[ev.event_id] = (ev, cands)  # so decision-only replays keep live events
            state.out.results.append(r)
            state.refresh_derived()
            return {"accepted": True, "event_id": ev.event_id, "status": r.status, "confidence": r.confidence,
                    "acoustic_class": r.acoustic_class, "icao24": r.icao24}

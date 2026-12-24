"""Request handling that differs in live mode: node events, the windowed state, and parameter previews."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from dataclasses import fields
from typing import Any

from fastapi import HTTPException

from ..fusion.matcher import FusionParams, MatchResult
from ..ingest.node_protocol import NodeRejected, canonical


def _answer(ev_id: str, r: MatchResult | None, final: bool, **extra: Any) -> dict[str, Any]:
    d = {"accepted": True, "event_id": ev_id, "final": final, **extra}
    if r is not None:
        d |= {"status": r.status, "confidence": r.confidence, "acoustic_class": r.acoustic_class, "icao24": r.icao24}
    return d


def _is_genuine(gateway: Any, payload: dict[str, Any]) -> bool:
    if gateway.authentic(payload):
        return True
    return bool(gateway.allow_unsigned) and not payload.get("sig")


def accept_live_event(state: Any, payload: Any, detector: Any = None) -> dict[str, Any]:
    """Verify, store, answer. A node that never got our answer sends the same signed bytes again: that is
    recognised by its digest and answered from the stored event instead of being refused as a replay."""
    engine = state.engine
    if not isinstance(payload, dict):
        raise HTTPException(400, "expected a JSON object")
    digest = hashlib.sha256(canonical(payload)).hexdigest()
    with state.lock:
        known = state.store.event_by_digest(digest)
        if known is not None and _is_genuine(state.gateway, payload):
            i = engine.index.get(known)
            return _answer(known, engine.out.results[i] if i is not None else None, engine.is_final(known), duplicate=True)
        waiting = state.unstored.get(digest)
        if waiting is not None and _is_genuine(state.gateway, payload):
            ev, st = waiting
        else:
            try:
                ev, st = state.gateway.verify(payload)
            except NodeRejected as e:
                raise HTTPException(403, f"rejected: {e}") from e
            except sqlite3.Error as e:   # the replay window could not be saved, so nothing was accepted
                raise HTTPException(503, "could not store the event; send it again", headers={"Retry-After": "5"}) from e
        image, ev.image_crop_b64 = ev.image_crop_b64, None   # keyframes are not kept in memory or written to the database
        try:
            r = engine.ingest(ev, st, digest)
        except sqlite3.Error as e:
            # accepted but not stored (disk full, say). Never claim otherwise: the node retries, and because
            # its nonce is used up by now, the verified event is kept here for that retry.
            ev.image_crop_b64 = image
            state.unstored[digest] = (ev, st)
            while len(state.unstored) > 1000:
                state.unstored.pop(next(iter(state.unstored)))
            raise HTTPException(503, "could not store the event; send it again", headers={"Retry-After": "5"}) from e
        state.unstored.pop(digest, None)
        if st.node_id not in {s.node_id for s in state.world.stations}:
            state.world.stations.append(st)
        if image:
            _queue_keyframe(state, ev, image, detector)
        return _answer(ev.event_id, r, False)


def _queue_keyframe(state: Any, ev: Any, image: str, detector: Any) -> None:
    """Gate a keyframe and hand it to the camera worker. The node is not kept waiting for the detector."""
    from ..perception.trigger import should_run_vision
    from ..perception.vision_link import KeyframeWorker, frame_time, load_cameras
    engine = state.engine
    st = engine.stations[ev.node_id]
    if state.camera_worker is None:
        state.camera_worker = KeyframeWorker(lambda event_id, result, obs: _keyframe_done(state, event_id, result, obs))
    t = ev.t_obs - st.clock_offset_s
    run, why = should_run_vision(t, st, [ev], state.world.tracks, last_run_t=state.camera_last.get(ev.node_id))
    result = {"event_id": ev.event_id, "node_id": ev.node_id, "gate": why}
    if not run:
        result["status"] = "skipped by gate"
    elif state.camera_worker.submit(ev.event_id, image, frame_time(ev), load_cameras(state.data_dir / "cameras.json").get(ev.node_id),
                                    detector, dict(result)):
        state.camera_last[ev.node_id] = t
        result["status"] = "waiting for the detector"
    else:
        result["status"] = "skipped: too many frames are waiting"
    _keep_vision(state, result)


def _keep_vision(state: Any, result: dict[str, Any]) -> None:
    state.vision[result["event_id"]] = result
    while len(state.vision) > 1000:
        state.vision.pop(next(iter(state.vision)))


def _keyframe_done(state: Any, event_id: str, result: dict[str, Any], obs: dict[str, Any] | None) -> None:
    """The detector is finished (camera worker thread)."""
    from ..perception.vision_link import compare
    engine = state.engine
    with state.lock:
        if obs is not None:
            r = engine.add_camera(event_id, obs)
            if r is None:
                result["status"] += " (too late: the event was already decided)"
            elif cm := compare(engine.events[event_id], engine.stations[r.node_id], state.world.tracks, r.icao24):
                result["crossmodal"] = cm
        _keep_vision(state, result)
        state.touch()


def live_state(state: Any, hours: float) -> dict[str, Any]:
    """The last ``hours`` of events and tracks, plus every incident still in memory with its own events."""
    engine = state.engine
    hours = min(max(hours, 0.1), engine.memory_s / 3600)
    now = time.time()
    reports = {p.stem for p in (state.data_dir / "reports").glob("*.json")}
    with state.lock:
        o = state.out
        newest = max((e.t_obs for e in state.world.events), default=now)
        t1 = max(newest, now) if engine.adsb_store is not None else newest   # a recorded session has its own clock
        t0 = t1 - hours * 3600
        shown = {e for i in o.incidents for e in i.event_ids}
        events = [e for e in state.world.events if e.t_obs >= t0 or e.event_id in shown]
        ids = {e.event_id for e in events}
        return {
            "params": o.params.to_dict(), "stations": [s.to_dict() for s in o.stations],
            "results": [{**r.to_dict(), "final": engine.is_final(r.event_id)} for r in o.results if r.event_id in ids],
            "chains": [c.to_dict() for c in o.chains if any(e in ids for e in c.event_ids)],
            "incidents": [{**i.to_dict(), "has_report": i.event_ids[0] in reports} for i in o.incidents],
            "calibration": {k: v.to_dict() for k, v in o.calibration.items()},
            "gnss": [g.to_dict() for g in o.gnss if g.flags], "interference": [c.__dict__ for c in o.interference],
            "latency_ms": o.latency_ms, "tdoa_fixes": [f.to_dict() for f in o.tdoa_fixes],
            "events": [{**e.to_dict(), "truth": None} for e in events],
            "tracks": [t.to_dict(max_points=80) for t in state.world.tracks if t.points and t.t_end >= t0],
            "t_range": [t0, t1], "synthetic": bool((getattr(state.world, "context", None) or {}).get("synthetic")),
            "live": engine.status(now), "hours": hours,
        }


def live_rerun(state: Any, body: dict[str, Any], decision_only: set[str]) -> dict[str, Any]:
    """In live mode new parameters are first a what-if. With ``"apply": true`` they are used from now on; decisions
    already made are history and are not rewritten."""
    engine = state.engine
    allowed = {f.name for f in fields(FusionParams)}
    cur = engine.params.to_dict()
    changes = {k: v for k, v in body.items() if k in allowed and not isinstance(cur.get(k), dict) and v != cur.get(k)}
    for k, v in changes.items():
        if not isinstance(v, (bool, int, float)):
            raise HTTPException(400, f"{k} must be a number")
    p = FusionParams.from_dict({**cur, **changes})
    t = time.perf_counter()
    res = engine.preview(p, set(changes) <= decision_only)
    mode, version = "preview", None
    if body.get("apply") is True:
        mode = "applied to new events"
        with state.lock:
            version = engine.set_params(p)
            state.params = p
    return {"mode": mode, "ms": round((time.perf_counter() - t) * 1000, 1), "params": p.to_dict(), "params_version": version, **res}

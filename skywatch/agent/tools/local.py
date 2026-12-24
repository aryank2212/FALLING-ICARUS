"""Tools over SKYWATCH's own logged data (ADS-B store, events, fusion output)."""

from __future__ import annotations

from ...fusion.gnss import check_track
from ...geo import bearing_deg, haversine_m
from .base import Tool, ToolContext, ToolResult, obj


def adsb_history(ctx: ToolContext, t_start: float, t_end: float, lat: float, lon: float,
                 radius_km: float = 20.0) -> ToolResult:
    if t_end - t_start > 6 * 3600:
        raise ValueError("time window too large (max 6 h)")
    out = []
    for tr in ctx.world.tracks:
        best = None
        for p in tr.points:
            if t_start <= p.t <= t_end:
                d = haversine_m(lat, lon, p.lat, p.lon)
                if d <= radius_km * 1000 and (best is None or d < best[0]):
                    best = (d, p)
        if best:
            d, p = best
            out.append({"icao24": tr.icao24, "callsign": tr.callsign, "category": tr.category or "unknown",
                        "closest_km": round(d / 1000, 2), "closest_time": p.t, "alt_m": round(p.alt_m),
                        "bearing_from_point_deg": round(bearing_deg(lat, lon, p.lat, p.lon)),
                        "gs_mps": p.gs_mps})
    out.sort(key=lambda x: x["closest_km"])
    return ToolResult({"window": [t_start, t_end], "center": [lat, lon], "radius_km": radius_km,
                       "n_aircraft": len(out), "aircraft": out[:25]}, "C", "local:adsb_store")


def event_details(ctx: ToolContext, event_id: str) -> ToolResult:
    ev = next((e for e in ctx.world.events if e.event_id == event_id), None)
    if ev is None:
        raise ValueError(f"no event {event_id}")
    r = ctx.fusion.result_for(event_id)
    d = ev.to_dict()
    d.pop("truth", None)  # never leak ground truth to the agent
    return ToolResult({"event": d, "fusion": r.to_dict() if r else None}, "D", "local:events+fusion")


def gnss_plausibility(ctx: ToolContext, icao24: str) -> ToolResult:
    tr = next((t for t in ctx.world.tracks if t.icao24 == icao24.lower()), None)
    if tr is None:
        raise ValueError(f"no ADS-B track for {icao24}")
    return ToolResult(check_track(tr).to_dict(), "A", "local:adsb_store")


def node_health(ctx: ToolContext, node_id: str) -> ToolResult:
    st = next((s for s in ctx.fusion.stations if s.node_id == node_id), None)
    if st is None:
        raise ValueError(f"no node {node_id}")
    evs = [e for e in ctx.world.events if e.node_id == node_id]
    res = [r for r in ctx.fusion.results if r.node_id == node_id]
    by_status: dict[str, int] = {}
    for r in res:
        by_status[r.status] = by_status.get(r.status, 0) + 1
    cal = ctx.fusion.calibration.get(node_id)
    span_h = max((max(e.t_obs for e in evs) - min(e.t_obs for e in evs)) / 3600, 1 / 60) if evs else 1
    node = st.to_dict()
    if cal is None:
        # 0.0 here is an assumption, not a measurement; say so, or a model will read it as "no drift"
        node["clock_offset_s"] = "unknown (uncalibrated; 0 assumed for matching)"
    return ToolResult({
        "node": node, "events_total": len(evs), "events_per_hour": round(len(evs) / span_h, 1),
        "decisions": by_status, "calibration": cal.to_dict() if cal else "not calibrated (insufficient confident passes)",
        "matched_fraction": round(by_status.get("matched", 0) / max(len(res), 1), 3),
        "note": "A healthy node matches a steady fraction of events to ADS-B. A node that suddenly reports many "
                "unknowns while its neighbours do not may be faulty, mis-timed, or spoofed.",
    }, "A", "local:fusion")


def neighbour_coverage(ctx: ToolContext, t: float, window_s: float = 180.0) -> ToolResult:
    """What every node heard around time t: lets the agent test 'why did only one node hear it?'"""
    rows = []
    for st in ctx.fusion.stations:
        near = [r for r in ctx.fusion.results if r.node_id == st.node_id
                and abs(next(e.t_obs for e in ctx.world.events if e.event_id == r.event_id) - t) <= window_s]
        rows.append({"node_id": st.node_id, "n_events": len(near),
                     "detections": [{"event_id": r.event_id, "decision": r.status, "class": r.acoustic_class}
                                    for r in near][:10]})
    return ToolResult({"t": t, "window_s": window_s, "nodes": rows}, "A", "local:fusion")


def tools() -> list[Tool]:
    # All of these only read logged data, so calls requested together may run in parallel.
    num = {"type": "number"}
    return [
        Tool("adsb_history", "List ADS-B aircraft near a point during a time window (unix seconds), with closest approach.",
             obj({"t_start": num, "t_end": num, "lat": {"type": "number", "minimum": -90, "maximum": 90},
                  "lon": {"type": "number", "minimum": -180, "maximum": 180},
                  "radius_km": {"type": "number", "minimum": 0.1, "maximum": 100}}, ["t_start", "t_end", "lat", "lon"]),
             adsb_history, "C", parallel_safe=True),
        Tool("event_details", "Full acoustic event and its fusion evidence breakdown (candidate tracks, likelihood terms).",
             obj({"event_id": {"type": "string"}}, ["event_id"]), event_details, "D", parallel_safe=True),
        Tool("gnss_plausibility", "Check an ADS-B track for physically implausible positions (spoofing/jamming signatures).",
             obj({"icao24": {"type": "string"}}, ["icao24"]), gnss_plausibility, "A", parallel_safe=True),
        Tool("node_health", "Health, calibration and decision statistics for a sensor node.",
             obj({"node_id": {"type": "string"}}, ["node_id"]), node_health, "A", parallel_safe=True),
        Tool("neighbour_coverage", "What each sensor node detected within window_s seconds of time t.",
             obj({"t": num, "window_s": {"type": "number", "minimum": 10, "maximum": 1800}}, ["t"]), neighbour_coverage, "A", parallel_safe=True),
    ]

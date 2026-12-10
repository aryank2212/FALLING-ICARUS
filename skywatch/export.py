"""GeoJSON and KML export of nodes, ADS-B tracks, incidents, GNSS interference and TDOA fixes.

For GIS tools (QGIS, Google Earth) and for sharing a case with another analyst. Exports carry
what the dashboard shows and nothing more: ground truth from synthetic scenarios is never
included, and the ``synthetic`` flag is carried so a synthetic export cannot pass for real data.
Coordinates are WGS84 lon/lat (RFC 7946 order in GeoJSON), altitudes in metres.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any
from xml.sax.saxutils import escape


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).isoformat().replace("+00:00", "Z")


def _feature(geom: dict, props: dict) -> dict:
    return {"type": "Feature", "geometry": geom, "properties": props}


def build_geojson(world: Any, out: Any, *, t0: float | None = None, t1: float | None = None,
                  max_points: int = 2000, layers: set[str] | None = None) -> dict:
    """FeatureCollection over an optional time window. ``layers`` limits what is exported
    (nodes, tracks, incidents, interference, tdoa)."""
    want = layers or {"nodes", "tracks", "incidents", "interference", "tdoa"}
    inw = (lambda t: (t0 is None or t >= t0) and (t1 is None or t <= t1))
    feats: list[dict] = []
    if "nodes" in want:
        for s in out.stations:
            feats.append(_feature({"type": "Point", "coordinates": [s.lon, s.lat, s.alt_m]},
                                  {"layer": "node", "node_id": s.node_id, "clock_offset_s": s.clock_offset_s}))
    if "tracks" in want:
        gnss = {g.icao24: g for g in out.gnss}
        for tr in world.tracks:
            pts = [p for p in tr.points if inw(p.t)]
            if len(pts) < 2:
                continue
            step = max(1, len(pts) // max_points)
            pts = pts[::step]
            g = gnss.get(tr.icao24)
            feats.append(_feature(
                {"type": "LineString", "coordinates": [[p.lon, p.lat, p.alt_m] for p in pts]},
                {"layer": "track", "icao24": tr.icao24, "callsign": tr.callsign, "category": tr.category,
                 "times": [_iso(p.t) for p in pts], "t_start": _iso(pts[0].t), "t_end": _iso(pts[-1].t),
                 "gnss_plausibility": g.plausibility if g else None,
                 "gnss_flags": sorted({f.kind for f in g.flags}) if g else []}))
    if "incidents" in want:
        for i in out.incidents:
            if not (inw(i.t_first) or inw(i.t_last)):
                continue
            feats.append(_feature({"type": "Point", "coordinates": [i.lon, i.lat]},
                                  {"layer": "incident", "incident_id": i.incident_id, "status": i.status,
                                   "class": i.acoustic_class, "priority": round(i.priority, 3),
                                   "p_unknown": round(i.max_p_unknown, 3), "corroborated": i.corroborated,
                                   "nodes": i.node_ids, "t_first": _iso(i.t_first), "t_last": _iso(i.t_last),
                                   "location_note": "approximate: centroid of the detecting nodes"}))
    if "interference" in want:
        for c in out.interference:
            h = 0.05  # cells are 0.1 deg; centre +- half a cell
            ring = [[c.lon - h, c.lat - h], [c.lon + h, c.lat - h], [c.lon + h, c.lat + h],
                    [c.lon - h, c.lat + h], [c.lon - h, c.lat - h]]
            feats.append(_feature({"type": "Polygon", "coordinates": [ring]},
                                  {"layer": "gnss_interference", "fraction_degraded": c.fraction,
                                   "aircraft_degraded": c.n_aircraft_degraded, "aircraft_total": c.n_aircraft_total}))
    if "tdoa" in want:
        for f in getattr(out, "tdoa_fixes", []) or []:
            d = f if isinstance(f, dict) else f.to_dict()
            if d.get("t") is not None and not inw(d["t"]):
                continue
            feats.append(_feature({"type": "Point", "coordinates": [d["lon"], d["lat"]]},
                                  {"layer": "tdoa_fix", **{k: v for k, v in d.items() if k not in ("lat", "lon")}}))
    return {"type": "FeatureCollection",
            "properties": {"generator": "SKYWATCH", "exported": _iso(dt.datetime.now(dt.UTC).timestamp()),
                           "synthetic": bool(getattr(world, "context", {}).get("synthetic")),
                           "window": [None if t0 is None else _iso(t0), None if t1 is None else _iso(t1)]},
            "features": feats}


_STYLE = {"node": "ff00ffff", "track": "ffd0a040", "incident": "ff3c3cff", "gnss_interference": "7f00a5ff",
          "tdoa_fix": "ff00ff00"}


def geojson_to_kml(fc: dict) -> str:
    """Minimal KML 2.2 (Placemarks with ExtendedData) from :func:`build_geojson` output."""
    def coords(cs: list) -> str:
        return " ".join(",".join(str(round(v, 7)) for v in (c if len(c) == 3 else [*c, 0])) for c in cs)

    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2">', "<Document>",
           f"<name>SKYWATCH export{' (SYNTHETIC)' if fc['properties'].get('synthetic') else ''}</name>"]
    for k, c in _STYLE.items():
        out.append(f'<Style id="{k}"><LineStyle><color>{c}</color><width>2</width></LineStyle>'
                   f'<PolyStyle><color>{c}</color></PolyStyle><IconStyle><color>{c}</color></IconStyle></Style>')
    for f in fc["features"]:
        p, g = f["properties"], f["geometry"]
        name = p.get("incident_id") or p.get("callsign") or p.get("icao24") or p.get("node_id") or p["layer"]
        data = "".join(f'<Data name="{escape(str(k))}"><value>{escape(json.dumps(v) if isinstance(v, (list, dict)) else str(v))}</value></Data>'
                       for k, v in p.items() if k != "times")
        if g["type"] == "Point":
            geom = f"<Point><coordinates>{coords([g['coordinates']])}</coordinates></Point>"
        elif g["type"] == "LineString":
            geom = f"<LineString><altitudeMode>absolute</altitudeMode><coordinates>{coords(g['coordinates'])}</coordinates></LineString>"
        else:
            geom = (f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{coords(g['coordinates'][0])}"
                    "</coordinates></LinearRing></outerBoundaryIs></Polygon>")
        ts = ""
        if "t_start" in p:
            ts = f"<TimeSpan><begin>{p['t_start']}</begin><end>{p['t_end']}</end></TimeSpan>"
        elif "t_first" in p:
            ts = f"<TimeSpan><begin>{p['t_first']}</begin><end>{p['t_last']}</end></TimeSpan>"
        out.append(f"<Placemark><name>{escape(str(name))}</name>{ts}<styleUrl>#{p['layer']}</styleUrl>"
                   f"<ExtendedData>{data}</ExtendedData>{geom}</Placemark>")
    out += ["</Document>", "</kml>"]
    return "\n".join(out)

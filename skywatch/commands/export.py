"""`skywatch export`: GeoJSON or KML of nodes, tracks, incidents, GNSS interference and TDOA fixes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..cli import _params, _world
    from ..export import build_geojson, geojson_to_kml
    from ..fusion.anomaly import build_incidents
    from ..pipeline import run_fusion
    w = _world(a)
    out = run_fusion(w.stations, w.tracks, w.events, _params(None), weather=(getattr(w, "context", None) or {}).get("weather"))
    if not out.incidents:
        out.incidents = build_incidents(out.results, {e.event_id: e for e in w.events},
                                        {s.node_id: s for s in out.stations})
    layers = set(a.layers.split(",")) if a.layers else None
    fc = build_geojson(w, out, t0=a.t0, t1=a.t1, layers=layers)
    fmt = a.format or ("kml" if a.out.endswith(".kml") else "geojson")
    text = geojson_to_kml(fc) if fmt == "kml" else json.dumps(fc)
    Path(a.out).write_text(text)
    print(f"wrote {a.out}: {len(fc['features'])} features ({fmt})")
    return 0


def register(sub) -> None:
    p = sub.add_parser("export", help="export nodes, tracks, incidents, interference as GeoJSON or KML")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--scenario")
    src.add_argument("--session")
    p.add_argument("--seed", type=int, default=7, help="synthetic seed when no scenario/session is given")
    p.add_argument("--out", required=True, help="output file (.geojson or .kml)")
    p.add_argument("--format", choices=["geojson", "kml"])
    p.add_argument("--t0", type=float, help="window start (unix seconds)")
    p.add_argument("--t1", type=float, help="window end (unix seconds)")
    p.add_argument("--layers", help="comma list of nodes,tracks,incidents,interference,tdoa")
    p.set_defaults(fn=run)

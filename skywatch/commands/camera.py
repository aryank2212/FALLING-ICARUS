"""`skywatch camera`: tell SKYWATCH where a node's camera points (writes <data-dir>/cameras.json)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any


def _save(path: Path, node: str, entry: dict[str, Any]) -> None:
    from ..perception.vision_link import camera_from_dict
    camera_from_dict(entry)   # never write what the loader would skip
    entries = json.loads(path.read_text()) if path.exists() else {}
    entries[node] = {k: v for k, v in entry.items() if v is not None}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(entries, indent=2) + "\n")
    tmp.replace(path)


def _when(text: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise argparse.ArgumentTypeError("give the time with a zone, for example 2026-06-01T12:00:00+02:00 or ...Z")
    return t


def _station(store: Any, a: argparse.Namespace) -> Any:
    from ..models import Station
    st = next((s for s in store.stations() if s.node_id == a.node), None) if store else None
    if a.lat is not None and a.lon is not None:
        return Station(a.node, a.lat, a.lon, st.alt_m if st else 0.0)
    return st


def _fit(a: argparse.Namespace, path: Path) -> int:
    from ..fusion.crossmodal import sky_position
    from ..imaging.sun import solar_position
    from ..ingest.adsb import AdsbStore
    from ..perception.camera_fit import FitError, Sighting, fit, from_detections
    from ..storage import Store
    db, adsb_db = Path(a.data_dir) / "cases.sqlite", Path(a.adsb)
    store = Store(db) if db.exists() else None
    adsb = AdsbStore(adsb_db) if adsb_db.exists() else None
    st = _station(store, a)
    if st is None:
        print(f"the position of {a.node} is not known yet; give --lat and --lon")
        return 2
    w, h = a.size or (0, 0)
    sights = []
    for x, y, az, el in a.point or []:
        sights.append(Sighting((x - w / 2) / max(w, 1), (y - h / 2) / max(w, 1), [(az, el)]))
    for x, y, when in a.sun or []:
        sun = solar_position(st.lat, st.lon, _when(when))
        if float(sun["elevation_deg"] or 0) < 0:
            print(f"the sun was below the horizon at {when}")
            return 2
        sights.append(Sighting((float(x) - w / 2) / max(w, 1), (float(y) - h / 2) / max(w, 1),
                               [(float(sun["azimuth_deg"] or 0), float(sun["elevation_deg"] or 0))]))
    for x, y, icao, when in a.aircraft or []:
        t = _when(when).timestamp()
        tr = next((k for k in (adsb.tracks(t - 60, t + 60) if adsb else []) if k.icao24 == icao.lower()), None)
        sky = sky_position(tr, st, t) if tr else None
        if sky is None:
            print(f"no recorded ADS-B position for {icao} at {when}")
            return 2
        sights.append(Sighting((float(x) - w / 2) / max(w, 1), (float(y) - h / 2) / max(w, 1), [sky[:2]]))
    if sights and not a.size:
        print("--size WIDTHxHEIGHT of the photo is needed with --point, --sun and --aircraft")
        return 2
    if a.from_traffic:
        if store is None or adsb is None:
            print("no live events or no recorded ADS-B positions yet")
            return 2
        seen, width = from_detections(store.events(), st, lambda t: adsb.tracks(t - 60, t + 60))
        sights, w = sights + seen, w or width
    try:
        # pairs made automatically can be wrong, so more of them have to agree
        f = fit(sights, w, a.hfov, min_used=6 if a.from_traffic and not (a.point or a.sun or a.aircraft) else 2)
    except FitError as e:
        print(f"could not calibrate {a.node}: {e}")
        return 1
    c = f.camera
    print(f"{a.node}: heading {c.heading_deg:.1f}, elevation {c.elevation_deg:.1f}, roll {c.roll_deg:.1f}, field of view {c.hfov_deg:.1f} deg")
    print(f"fits {f.used} of {f.total} sightings within {f.rms_deg:.1f} deg; pointing uncertainty set to {c.sigma_deg:.1f} deg")
    if a.dry_run:
        return 0
    _save(path, a.node, {"heading_deg": c.heading_deg, "elevation_deg": c.elevation_deg, "roll_deg": c.roll_deg, "hfov_deg": c.hfov_deg,
                         "width_px": w, "sigma_deg": c.sigma_deg})
    print(f"saved to {path}; used from the next camera frame on")
    return 0


def run(a: argparse.Namespace) -> int:
    from ..perception.vision_link import load_cameras
    path = Path(a.data_dir) / "cameras.json"
    if a.action == "list":
        cams = load_cameras(path)
        for node, c in sorted(cams.items()):
            el = "elevation unknown" if c.elevation_deg is None else f"elevation {c.elevation_deg:g}"
            print(f"{node}: heading {c.heading_deg:g}, {el}, roll {c.roll_deg:g}, field of view {c.hfov_deg:g}, uncertainty {c.sigma_deg:g} deg")
        if not cams:
            print("no calibrated cameras")
        return 0
    if a.action == "fit":
        return _fit(a, path)
    try:
        _save(path, a.node, {"heading_deg": a.heading, "elevation_deg": a.elevation, "roll_deg": a.roll, "hfov_deg": a.hfov,
                             "width_px": a.width, "sigma_deg": a.sigma})
    except ValueError as e:
        print(f"error: {e}")
        return 2
    print(f"saved to {path}")
    return 0


def _size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def register(sub: Any) -> None:
    p = sub.add_parser("camera", help="calibrate the camera of a sensor node, so its pictures count as evidence")
    act = p.add_subparsers(dest="action", required=True)
    q = act.add_parser("list", help="show calibrated cameras")
    q.set_defaults(fn=run)
    s = act.add_parser("set", help="enter the pointing by hand (compass and level)")
    s.add_argument("node")
    s.add_argument("--heading", type=float, required=True, help="true azimuth of the middle of the picture")
    s.add_argument("--elevation", type=float, help="degrees above the horizon; without it only left-right position counts")
    s.add_argument("--hfov", type=float, required=True, help="horizontal field of view in degrees (many phones: 65 to 70)")
    s.add_argument("--roll", type=float, default=0.0)
    s.add_argument("--width", type=int, default=1920, help="picture width in pixels")
    s.add_argument("--sigma", type=float, default=8.0, help="how far off these values may be, in degrees")
    f = act.add_parser("fit", help="work the pointing out from the sun, known aircraft or passing traffic")
    f.add_argument("node")
    f.add_argument("--from-traffic", action="store_true", help="use stored detections and the ADS-B aircraft that were nearby")
    f.add_argument("--sun", nargs=3, action="append", metavar=("X", "Y", "TIME"), help="pixel of the sun and when")
    f.add_argument("--aircraft", nargs=4, action="append", metavar=("X", "Y", "ICAO24", "TIME"), help="pixel of a known aircraft and when")
    f.add_argument("--point", nargs=4, type=float, action="append", metavar=("X", "Y", "AZIMUTH", "ELEVATION"))
    f.add_argument("--size", type=_size, metavar="WxH", help="size of the picture the pixels were read from")
    f.add_argument("--hfov", type=float, help="field of view if you know it; otherwise it is fitted too")
    f.add_argument("--lat", type=float)
    f.add_argument("--lon", type=float)
    f.add_argument("--adsb", default=os.environ.get("SKYWATCH_DB", "data/runtime/skywatch.sqlite"),
                   help="database of recorded ADS-B positions")
    f.add_argument("--dry-run", action="store_true")
    for x in (q, s, f):
        x.add_argument("--data-dir", default="data/runtime")
        x.set_defaults(fn=run)

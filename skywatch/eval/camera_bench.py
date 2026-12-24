"""How much does a camera help matching? **Simulated**: scenario aircraft, a geometric camera and a detector that
behaves as measured on real photos (`vision_eval.py`). No picture is involved, so this tests the use of camera
evidence, not detection.

The simulated camera is not the one the matcher assumes: its true pointing differs from the calibration, cloud hides
more aircraft than ``CLEAR_SKY`` expects, and detections are drawn from a different curve.

Two set-ups: ``fixed`` cameras point somewhere at random, like a phone on a balcony. ``aimed`` cameras happen to
point within about 15 degrees of whatever made the sound; no real camera does, but it shows what the evidence is
worth once an aircraft is in the picture.
"""

from __future__ import annotations

import dataclasses
import math
import random
import sys
from collections import Counter
from typing import Any

from ..fusion.crossmodal import CameraModel, sky_position, span_m
from ..fusion.matcher import FusionParams
from ..models import Station, Track
from ..pipeline import run_fusion
from ..sim.synthetic import Scenario, generate
from .metrics import parse_truth

SIZE = (1920, 1080)


def true_p_detect(width_px: float) -> float:
    """Measured shares, joined by straight lines (docs/vision-evaluation.md)."""
    pts = [(3, 0.0), (6, 0.28), (10, 0.72), (16, 0.94), (56, 0.97), (300, 0.97)]
    if width_px <= pts[0][0]:
        return 0.0
    for (a, pa), (b, pb) in zip(pts, pts[1:]):
        if width_px <= b:
            return pa + (pb - pa) * (width_px - a) / (b - a)
    return pts[-1][1]


def photograph(st: Station, cam: CameraModel, sky: list[Track], t: float, cloud: float, rng: random.Random) -> list[dict[str, Any]]:
    """Boxes a detector would report. ``cam`` is where the camera really points."""
    w, h = SIZE
    boxes = []
    if rng.random() >= cloud:   # overcast hides everything
        for tr in sky:
            p = sky_position(tr, st, t)
            at = cam.project(p[0], p[1]) if p and p[1] > 0 else None
            if p is None or at is None or abs(at[0]) > w / 2 or abs(at[1]) > h / 2:
                continue
            size = cam.focal_px * span_m(tr) / p[2] * rng.uniform(0.6, 1.1)   # seen at an angle
            if rng.random() < true_p_detect(size):
                x, y = w / 2 + at[0] + rng.gauss(0, 2), h / 2 + at[1] + rng.gauss(0, 2)
                boxes.append({"label": "aircraft", "confidence": 0.7, "box_xyxy": [x - size / 2, y - size / 6, x + size / 2, y + size / 6]})
    if rng.random() < 0.1:      # a bird, now and then mistaken for an aircraft
        x, y, s = rng.uniform(0, w), rng.uniform(0, h), math.exp(rng.uniform(1.8, 5))
        boxes.append({"label": "aircraft" if rng.random() < 0.2 else "bird", "confidence": 0.5, "box_xyxy": [x - s / 2, y - s / 3, x + s / 2, y + s / 3]})
    return boxes


def _askew(a: CameraModel, error_deg: float, turn: float) -> CameraModel:
    el = a.elevation_deg or 0.0
    return dataclasses.replace(a, heading_deg=a.heading_deg + error_deg * math.cos(turn) / math.cos(math.radians(el)),
                               elevation_deg=el + error_deg * math.sin(turn))


def add_cameras(sc: Scenario, aimed: bool, pointing_error_deg: float, cloud: float, seed: int) -> dict[str, int]:
    """Give every event a frame taken at the loudest moment. Counts events whose true source was in the picture."""
    rng = random.Random(seed)
    st = {s.node_id: s for s in sc.stations}
    everything = sc.tracks + sc.hidden_tracks
    by_id = {t.icao24: t for t in everything}
    fixed = {n: CameraModel(rng.uniform(0, 360), 66.0, SIZE[0], rng.uniform(25, 60), 0.0, 3.0) for n in st}
    turn = {n: rng.uniform(0, 2 * math.pi) for n in st}
    in_view = 0
    for e in sc.events:
        t = e.t_obs - sc.true_clock_offsets.get(e.node_id, 0.0)
        source = by_id.get(parse_truth(e.truth or "")[1] or "")
        p = sky_position(source, st[e.node_id], t) if source else None
        cam = fixed[e.node_id]
        if aimed:
            az, el = (p[0], p[1]) if p else (rng.uniform(0, 360), 30.0)
            cam = dataclasses.replace(cam, heading_deg=(az + rng.gauss(0, 15)) % 360, elevation_deg=min(80.0, max(5.0, el + rng.gauss(0, 8))))
        really = _askew(cam, pointing_error_deg, turn[e.node_id])
        at = really.project(p[0], p[1]) if p and p[1] > 0 else None
        in_view += at is not None and abs(at[0]) <= SIZE[0] / 2 and abs(at[1]) <= SIZE[1] / 2
        e.camera = {"t": e.t_obs, "size": list(SIZE), "dark": False, "model": dataclasses.asdict(cam),
                    "detections": photograph(st[e.node_id], really, everything, t, cloud, rng)}
    return {"source_in_view": in_view, "frames_with_aircraft": sum(any(d["label"] == "aircraft" for d in (e.camera or {})["detections"]) for e in sc.events)}


CASES: dict[str, tuple[bool, float, float] | None] = {   # aimed, pointing error, share of frames in cloud
    "sound only": None, "fixed": (False, 2.0, 0.4), "aimed": (True, 2.0, 0.4),
    "aimed, always overcast": (True, 2.0, 1.0), "aimed, knocked 25 deg askew": (True, 25.0, 0.4)}


def run(seeds: list[int], params: FusionParams | None = None) -> dict[str, Any]:
    """Per case: how many real aircraft sounds were put down to the right cause (that aircraft, or "unknown")."""
    p = params or FusionParams()
    out: dict[str, Any] = {}
    for name, c in CASES.items():
        n: Counter[str] = Counter()
        for seed in seeds:
            sc = generate(seed=seed)
            if c:
                n.update(add_cameras(sc, *c, seed))
            o = run_fusion(sc.stations, sc.tracks, sc.events, p, weather=sc.context.get("weather"))
            truth = {e.event_id: parse_truth(e.truth or "") for e in sc.events}
            for r in o.results:
                kind, icao, _ = truth[r.event_id]
                n[f"{kind}_events"] += 1
                n[f"{kind}_right"] += r.icao24 == icao if kind == "adsb" else r.status == kind
        out[name] = dict(sorted(n.items()))
    return out


def main(argv: list[str] | None = None) -> int:
    """``python -m skywatch.eval.camera_bench [seed ...]``"""
    seeds = [int(s) for s in (sys.argv[1:] if argv is None else argv)] or [101, 102, 103]
    for name, n in run(seeds).items():
        view = f"; true source in view {n['source_in_view']}, frames with an aircraft {n['frames_with_aircraft']}" if "source_in_view" in n else ""
        print(f"{name}: with ADS-B {n['adsb_right']}/{n['adsb_events']} right, without {n['unknown_right']}/{n['unknown_events']}, "
              f"noise {n['noise_right']}/{n['noise_events']}{view}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

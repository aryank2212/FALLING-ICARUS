"""Live-mode dashboard for the camera browser test (tests/ui/camera.mjs): one simulated aircraft, no network.

    python tests/ui/camera_server.py [port]

``POST /test/pass`` starts a pass and answers when its sound arrives and where the aircraft is in the picture at
that moment. The detector is a stand-in that reports a box there, or nothing after ``POST /test/detector?see=0``.
With ``SKYWATCH_REAL_DETECTOR=1`` RF-DETR looks at the picture instead (give the browser a suitable fake camera).
"""

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.update(SKYWATCH_NODE_KEYS="phone-1:k", SKYWATCH_OFFLINE="1", SKYWATCH_SETTLE_S="12")

import uvicorn  # noqa: E402

from skywatch.dashboard.app import create_app  # noqa: E402
from skywatch.fusion.crossmodal import CameraModel, sky_position, span_m  # noqa: E402
from skywatch.geo import destination  # noqa: E402
from skywatch.ingest.adsb import AdsbStore  # noqa: E402
from skywatch.ingest.replay import Session  # noqa: E402
from skywatch.models import Station, Track, TrackPoint  # noqa: E402
from skywatch.perception.rfdetr_tool import Detection  # noqa: E402

CLOSER = float(os.environ.get("PASS_CLOSER", 1.0))   # 0.6 makes the aircraft 16 px wide instead of 10
LAT, LON, SPEED, ALT, DIST = 52.05, 5.15, 80.0, 900.0 * CLOSER, 1500.0 * CLOSER
CAMERA = {"heading_deg": 75.0, "elevation_deg": 30.0, "hfov_deg": 66.0, "width_px": 1280, "sigma_deg": 3.0}
data = Path(tempfile.mkdtemp())
(data / "cameras.json").write_text(json.dumps({"phone-1": CAMERA}))
app = create_app(Session([Station("home", LAT, LON)], [], [], {}, "live"), data_dir=data, brain_kind="scripted")
sky = app.state.sky
now = {"cpa": time.time() - 3000, "see": True}
HEARD_AFTER_S = (DIST ** 2 + ALT ** 2) ** 0.5 / 340.3


def at(t: float) -> tuple[float, float]:
    """Northbound, passing DIST metres east of the phone at the moment of closest approach."""
    lat, lon = destination(LAT, LON, 90, DIST)
    return destination(lat, lon, 0, (t - now["cpa"]) * SPEED)


def in_picture(width: int, height: int) -> dict:
    t = now["cpa"] + HEARD_AFTER_S
    tr = Track("abc123", "TEST1", "A2", [TrackPoint(u, *at(u), ALT, SPEED, 0) for u in (t - 5, t + 5)])
    p = sky_position(tr, Station("phone-1", LAT, LON), t)
    cam = CameraModel(**CAMERA).scaled(width)
    x, y = cam.project(p[0], p[1])
    return {"x": width / 2 + x, "y": height / 2 + y, "width": cam.focal_px * span_m(tr) / p[2]}


def stand_in(im):
    if not now["see"]:
        return []
    b = in_picture(*im.size)
    x, y, w = b["x"], b["y"], b["width"]
    return [Detection("aircraft", "airplane", 0.8, (x - w / 2, y - w / 6, x + w / 2, y + w / 6), "stand-in")]


if not os.environ.get("SKYWATCH_REAL_DETECTOR"):
    app.state.vision_detector = stand_in


@app.post("/test/pass")
def start_pass() -> dict:
    now["cpa"] = time.time() + 1.0
    return {"heard_at": now["cpa"] + HEARD_AFTER_S, "picture": in_picture(1280, 720)}


@app.post("/test/detector")
def set_detector(see: int) -> dict:
    now["see"] = bool(see)
    return now


def poll() -> None:
    while True:
        t = time.time()
        lat, lon = at(t)
        near = abs(t - now["cpa"]) < 60
        row = {"icao24": "abc123", "t": t, "lat": lat, "lon": lon, "alt_m": ALT, "gs_mps": SPEED, "track_deg": 0.0, "category": "A2", "callsign": "TEST1"}
        other = {"icao24": "fff000", "t": t, "lat": 53.0, "lon": 6.0, "alt_m": 9000.0, "category": "A3"}
        sky.engine.on_poll(t, "sim", [row, other] if near else [other], None)
        time.sleep(0.5)


sky.engine.attach_adsb(AdsbStore())
for ago in (90, 60, 30):
    sky.engine.on_poll(time.time() - ago, "sim", [], None)
threading.Thread(target=poll, daemon=True).start()
sky.engine.start(sky.live_tick)
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8921, log_level="warning")

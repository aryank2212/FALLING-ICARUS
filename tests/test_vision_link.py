import base64
import io
import json
import math

from PIL import Image

from skywatch.fusion.crossmodal import CameraModel
from skywatch.geo import destination
from skywatch.models import AcousticEvent, Station, Track, TrackPoint
from skywatch.perception.rfdetr_tool import Detection
from skywatch.perception.vision_link import load_cameras, process_keyframe


def _jpeg(w=640, h=360):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 160, 220)).save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def _setup():
    st = Station("cam-1", 52.0, 5.0)
    lat, lon = destination(52.0, 5.0, 90, 3000)       # aircraft due east, 3 km, 1000 m up
    tr = Track("abc123", "T", "A3", [TrackPoint(t, *destination(lat, lon, 0, (t - 1000) * 100), 1000, 100, 0)
                                    for t in range(900, 1101, 5)])
    ev = AcousticEvent("cam-1-1", "cam-1", 1010.0, {"jet": 0.9, "prop": 0.1}, image_crop_b64=_jpeg())
    return st, tr, ev


def test_consistent_and_inconsistent_crossmodal():
    st, tr, ev = _setup()
    cam = {"cam-1": CameraModel(90.0, 60.0, 640)}
    r = math.hypot(3000, 1000)
    px = math.degrees(2 * math.atan(35 / (2 * r))) * 640 / 60
    good = [Detection("aircraft", "airplane", 0.8, (320 - px / 2, 100, 320 + px / 2, 110), "fake")]
    out = process_keyframe(ev, st, [ev], [tr], cam, "abc123", detector=lambda im: good)
    assert out["status"] == "detected" and out["crossmodal"]["consistent"], out
    bad = [Detection("aircraft", "airplane", 0.8, (10, 100, 200, 160), "fake")]   # far left, much too big
    out = process_keyframe(ev, st, [ev], [tr], cam, "abc123", detector=lambda im: bad)
    assert not out["crossmodal"]["consistent"] and out["crossmodal"]["reasons"]


def test_gate_unreadable_no_detector_no_calibration(tmp_path):
    st, tr, ev = _setup()
    quiet = AcousticEvent("q", "cam-1", 1010.0, {"bird": 1.0}, image_crop_b64=_jpeg())
    assert process_keyframe(quiet, st, [quiet], [], {}, None)["status"] == "skipped by gate"
    broken = AcousticEvent("b", "cam-1", 1010.0, {"jet": 1.0}, image_crop_b64="bm90IGFuIGltYWdl")
    assert process_keyframe(broken, st, [broken], [tr], {}, None)["status"].startswith("unreadable")

    def missing(im):
        raise RuntimeError("RF-DETR not installed")
    assert process_keyframe(ev, st, [ev], [tr], {}, None, detector=missing)["status"].startswith("no detector")
    det = [Detection("aircraft", "airplane", 0.8, (300, 100, 340, 110), "fake")]
    assert "no camera calibration" in process_keyframe(ev, st, [ev], [tr], {}, "abc123", detector=lambda im: det)["crossmodal"]
    (tmp_path / "cameras.json").write_text(json.dumps({"cam-1": {"heading_deg": 450, "hfov_deg": 60, "width_px": 640},
                                                       "bad": {"heading_deg": "x"}}))
    cams = load_cameras(tmp_path / "cameras.json")
    assert set(cams) == {"cam-1"} and cams["cam-1"].heading_deg == 90.0
    assert process_keyframe(AcousticEvent("n", "cam-1", 0, {"jet": 1}), st, [], [], {}, None) is None


def test_node_event_with_keyframe_reaches_api(tmp_path, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    from skywatch.dashboard.app import create_app
    from skywatch.ingest.replay import Session
    monkeypatch.setenv("SKYWATCH_ALLOW_UNSIGNED", "1")
    app = create_app(Session([Station("cam-1", 52.0, 5.0)], [], [], {}, "live"), data_dir=tmp_path, brain_kind="scripted")
    app.state.vision_detector = lambda im: [Detection("aircraft", "airplane", 0.9, (300, 100, 340, 110), "fake")]
    c = TestClient(app)
    p = {"v": 1, "node_id": "cam-1", "seq": 1, "nonce": "n1", "t": time.time(), "lat": 52.0, "lon": 5.0,
         "audio": {"class_probs": {"jet": 0.9, "prop": 0.1}, "snr_db": 12}, "image_crop_b64": _jpeg(320, 180)}
    assert c.post("/api/node/event", json=p).status_code == 200
    v = c.get("/api/vision").json()
    assert v and v[0]["event_id"].startswith("cam-1") and v[0]["gate"].startswith("acoustic event")
    assert all(e.image_crop_b64 is None for e in app.state.sky.world.events)   # keyframe not kept

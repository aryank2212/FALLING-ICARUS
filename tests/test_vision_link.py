import base64
import io
import json

from PIL import Image

from skywatch.fusion.crossmodal import CameraModel, sky_position
from skywatch.geo import destination
from skywatch.models import AcousticEvent, Station, Track, TrackPoint
from skywatch.perception.rfdetr_tool import Detection
from skywatch.perception.vision_link import KeyframeWorker, compare, load_cameras, look, process_keyframe


def _jpeg(w=640, h=360, colour=(120, 160, 220)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(buf, "JPEG")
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
    cam = {"cam-1": CameraModel(75.0, 60.0, 640)}
    az, _, r = sky_position(tr, st, ev.t_obs)          # where it is in the photo, not where the sound came from
    x, px = 320 + cam["cam-1"].project(az, 0)[0], cam["cam-1"].focal_px * 34 / r
    good = [Detection("aircraft", "airplane", 0.8, (x - px / 2, 100, x + px / 2, 110), "fake")]
    out = process_keyframe(ev, st, [ev], [tr], cam, detector=lambda im: good)
    res = compare(ev, st, [tr], "abc123")
    assert out["status"] == "detected" and res["consistent"], res
    bad = [Detection("aircraft", "airplane", 0.8, (10, 100, 200, 160), "fake")]   # far off, much too big
    process_keyframe(ev, st, [ev], [tr], cam, detector=lambda im: bad)
    res = compare(ev, st, [tr], "abc123")
    assert not res["consistent"] and res["reasons"]
    assert compare(ev, st, [tr], None) is None and compare(ev, st, [], "abc123") is None


def test_gate_unreadable_no_detector_no_calibration(tmp_path):
    st, tr, ev = _setup()
    quiet = AcousticEvent("q", "cam-1", 1010.0, {"bird": 1.0}, image_crop_b64=_jpeg())
    assert process_keyframe(quiet, st, [quiet], [], {})["status"] == "skipped by gate" and quiet.camera is None
    broken = AcousticEvent("b", "cam-1", 1010.0, {"jet": 1.0}, image_crop_b64="bm90IGFuIGltYWdl")
    assert process_keyframe(broken, st, [broken], [tr], {})["status"].startswith("unreadable") and broken.camera is None

    def missing(im):
        raise RuntimeError("RF-DETR not installed")
    assert process_keyframe(ev, st, [ev], [tr], {}, detector=missing)["status"].startswith("no detector") and ev.camera is None
    det = [Detection("aircraft", "airplane", 0.8, (300, 100, 340, 110), "fake"), Detection("vehicle", "car", 0.9, (0, 0, 9, 9), "fake")]
    out = process_keyframe(ev, st, [ev], [tr], {}, detector=lambda im: det)
    assert "no camera calibration" in out["crossmodal"] and len(ev.camera["detections"]) == 1 and ev.camera["model"] is None
    (tmp_path / "cameras.json").write_text(json.dumps({"cam-1": {"heading_deg": 450, "hfov_deg": 60, "width_px": 640},
                                                       "bad": {"heading_deg": "x"}, "nan": {"heading_deg": float("nan"), "hfov_deg": 60, "width_px": 640},
                                                       "wide": {"heading_deg": 1, "hfov_deg": 200, "width_px": 640}, "list": []}))
    cams = load_cameras(tmp_path / "cameras.json")
    assert set(cams) == {"cam-1"} and cams["cam-1"].heading_deg == 90.0 and cams["cam-1"].elevation_deg is None
    (tmp_path / "cameras.json").write_text("{half")
    assert load_cameras(tmp_path / "cameras.json") == {}
    assert process_keyframe(AcousticEvent("n", "cam-1", 0, {"jet": 1}), st, [], [], {}) is None


def test_huge_and_dark_pictures():
    out, obs = look(_jpeg(8000, 4000), 1.0, None, lambda im: [])
    assert "unusable keyframe size" in out["status"] and obs is None
    assert look(_jpeg(), 1.0, None, lambda im: [])[1]["dark"] is False
    assert look(_jpeg(colour=(5, 5, 12)), 1.0, None, lambda im: [])[1]["dark"] is True


def _payload(seq, **kw):
    import time
    return {"v": 1, "node_id": "cam-1", "seq": seq, "nonce": f"n{seq}", "t": time.time(), "lat": 52.0, "lon": 5.0,
            "audio": {"class_probs": {"jet": 0.9, "prop": 0.1}, "snr_db": 12}, "image_crop_b64": _jpeg(320, 180), **kw}


def _live(tmp_path, monkeypatch, detector):
    from fastapi.testclient import TestClient

    from skywatch.dashboard.app import create_app
    from skywatch.ingest.replay import Session
    monkeypatch.setenv("SKYWATCH_ALLOW_UNSIGNED", "1")
    app = create_app(Session([Station("cam-1", 52.0, 5.0)], [], [], {}, "live"), data_dir=tmp_path, brain_kind="scripted")
    app.state.vision_detector = detector
    return app.state.sky, TestClient(app)


def test_node_event_with_keyframe_reaches_api(tmp_path, monkeypatch):
    sky, c = _live(tmp_path, monkeypatch, lambda im: [Detection("aircraft", "airplane", 0.9, (300, 100, 340, 110), "fake")])
    assert c.post("/api/node/event", json=_payload(1)).status_code == 200
    sky.camera_worker.join()
    v = c.get("/api/vision").json()
    assert v and v[0]["event_id"].startswith("cam-1") and v[0]["gate"].startswith("acoustic event") and v[0]["status"] == "detected"
    assert all(e.image_crop_b64 is None for e in sky.world.events)   # keyframe not kept
    assert c.post("/api/node/event", json=_payload(2, image_t=5.0)).status_code == 403


def test_slow_detector_does_not_hold_up_events_and_camera_reaches_the_final_decision(tmp_path, monkeypatch):
    import threading
    import time
    go, started = threading.Event(), threading.Event()

    def slow(im):
        started.set()
        assert go.wait(20)
        return [Detection("aircraft", "airplane", 0.9, (150, 80, 170, 86), "fake")]
    (tmp_path / "cameras.json").write_text(json.dumps({"cam-1": {"heading_deg": 90, "elevation_deg": 30, "hfov_deg": 60, "width_px": 320}}))
    sky, c = _live(tmp_path, monkeypatch, slow)
    assert c.post("/api/node/event", json=_payload(1)).status_code == 200
    assert started.wait(10)
    t = time.perf_counter()
    assert c.post("/api/node/event", json=_payload(2)).status_code == 200 and c.get("/api/live/status").status_code == 200
    assert time.perf_counter() - t < 5 and c.get("/api/vision").json()[0]["status"] == "waiting for the detector"
    go.set()
    sky.camera_worker.join()
    ev = sky.world.events[0]
    assert ev.camera["detections"] and sky.store.events()[0].camera == ev.camera       # survives a restart
    raw = (tmp_path / "cases.sqlite").read_bytes() + b"".join(p.read_bytes() for p in tmp_path.glob("cases.sqlite-*"))
    assert _jpeg(320, 180)[:200].encode() not in raw                                      # the picture is not in the database
    assert c.get("/api/vision").json()[1]["status"] == "skipped by gate"                  # one frame per node in 10 s


def test_frame_after_the_final_decision_changes_nothing(tmp_path, monkeypatch):
    sky, c = _live(tmp_path, monkeypatch, lambda im: [])
    c.post("/api/node/event", json=_payload(1, image_crop_b64=None))
    sky.engine.tick(9e9)
    before = sky.out.results[0].to_dict()
    assert sky.engine.add_camera("cam-1-1", {"t": 1.0, "size": [320, 180], "model": None, "detections": []}) is None
    assert sky.out.results[0].to_dict() == before and sky.world.events[0].camera is None


def test_worker_refuses_when_full_and_survives_errors():
    import threading
    go, seen = threading.Event(), []

    def done(event_id, result, obs):
        seen.append(event_id)
        if event_id == "a":
            raise RuntimeError("boom")
    w = KeyframeWorker(done, size=1)

    def wait(im):
        go.wait(20)
        return []
    assert w.submit("a", _jpeg(), 1.0, None, wait, {})
    while not w._queue.empty():
        pass
    assert w.submit("b", _jpeg(), 1.0, None, wait, {}) and not w.submit("c", _jpeg(), 1.0, None, wait, {})
    go.set()
    w.join()
    assert seen == ["a", "b"]

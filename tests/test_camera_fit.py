import json
import random

import pytest

from skywatch.cli import main
from skywatch.fusion.crossmodal import CameraModel, sky_position
from skywatch.geo import angle_diff_deg, destination
from skywatch.models import AcousticEvent, Station, Track, TrackPoint
from skywatch.perception.camera_fit import FitError, Sighting, fit, from_detections

TRUE = CameraModel(212.0, 66.0, 1920, 38.0, 6.0)


def _sight(x, y, extra=()):
    az, el = TRUE.direction(x, y)
    return Sighting(x / 1920, y / 1920, [*extra, (az, el)])


def _close(c, heading=2.0):
    return abs(angle_diff_deg(c.heading_deg, TRUE.heading_deg)) < heading and abs(c.elevation_deg - 38) < 2 and abs(c.roll_deg - 6) < 4


def test_exact_points_give_the_camera_back():
    f = fit([_sight(-700, -300), _sight(600, 350), _sight(500, -400), _sight(-500, 300)], 1920)
    assert _close(f.camera, 0.5) and abs(f.camera.hfov_deg - 66) < 1 and f.used == 4 and f.camera.sigma_deg == 1.5
    f = fit([_sight(-700, -300), _sight(600, 350)], 1920, hfov_deg=66)
    assert _close(f.camera, 0.5)


def test_wrong_pairs_are_outvoted():
    rng = random.Random(3)
    s = []
    for i in range(14):
        crowd = [(rng.uniform(0, 360), rng.uniform(5, 70)) for _ in range(3)]
        q = _sight(rng.uniform(-900, 900), rng.uniform(-500, 500), crowd)
        s.append(Sighting(q.x, q.y, crowd) if i % 5 == 0 else q)      # every fifth true aircraft had no ADS-B
    f = fit(s, 1920, hfov_deg=66, min_used=6)
    assert _close(f.camera) and f.used >= 11


def test_refuses_when_it_cannot_know():
    with pytest.raises(FitError, match="at least"):
        fit([_sight(0, 0)], 1920)
    with pytest.raises(FitError, match="close together"):
        fit([_sight(0, 0), _sight(10, 5), _sight(5, 9)], 1920, hfov_deg=66)
    rng = random.Random(1)
    junk = [Sighting(rng.uniform(-.5, .5), rng.uniform(-.3, .3), [(rng.uniform(0, 360), rng.uniform(5, 80))]) for _ in range(12)]
    with pytest.raises(FitError):
        fit(junk, 1920, hfov_deg=66, min_used=6)


def _traffic(n=12):
    st, rng, tracks, events = Station("cam-1", 52.0, 5.0), random.Random(5), [], []
    for i in range(n):
        t = 1000.0 + 300 * i
        x, y = rng.uniform(-850, 850), rng.uniform(-480, 480)
        az, el = TRUE.direction(x, y)
        alt = 2500.0
        import math
        lat, lon = destination(52.0, 5.0, az, alt / math.tan(math.radians(el)))
        tr = Track(f"{i:06x}", "", "A3", [TrackPoint(u, *destination(lat, lon, 40, (u - t) * 150), alt, 150, 40) for u in range(int(t) - 50, int(t) + 51, 5)])
        tracks.append(tr)
        a, e, _ = sky_position(tr, st, t)
        x, y = TRUE.project(a, e)
        box = [960 + x - 10, 540 + y - 4, 960 + x + 10, 540 + y + 4]
        events.append(AcousticEvent(f"e{i}", "cam-1", t, {"jet": 1.0}, camera={
            "t": t, "size": [1920, 1080], "dark": False, "model": None, "detections": [{"label": "aircraft", "confidence": .8, "box_xyxy": box}]}))
    return st, tracks, events


def test_calibrates_itself_from_passing_traffic(tmp_path, capsys):
    from skywatch.ingest.adsb import AdsbStore
    from skywatch.storage import Store
    st, tracks, events = _traffic()
    s, w = from_detections(events, st, lambda t: tracks)
    assert w == 1920 and len(s) == 12 and _close(fit(s, w, 66, 6).camera)
    store = Store(tmp_path / "cases.sqlite")
    for e in events:
        store.add_event(e, st)
    db = AdsbStore(tmp_path / "adsb.sqlite")
    db.add([{"icao24": t.icao24, "t": p.t, "lat": p.lat, "lon": p.lon, "alt_m": p.alt_m, "category": t.category} for t in tracks for p in t.points])
    args = ["camera", "fit", "cam-1", "--from-traffic", "--hfov", "66", "--data-dir", str(tmp_path), "--adsb", str(tmp_path / "adsb.sqlite")]
    assert main(args) == 0
    assert "fits 12 of 12" in capsys.readouterr().out
    from skywatch.perception.vision_link import load_cameras
    assert _close(load_cameras(tmp_path / "cameras.json")["cam-1"])


def test_command_line_set_list_and_sun(tmp_path, capsys):
    d = ["--data-dir", str(tmp_path)]
    assert main(["camera", "set", "n1", "--heading", "210", "--elevation", "35", "--hfov", "66", *d]) == 0
    assert main(["camera", "set", "n2", "--heading", "210", "--hfov", "500", *d]) == 2      # refused, file untouched
    assert set(json.loads((tmp_path / "cameras.json").read_text())) == {"n1"}
    assert main(["camera", "list", *d]) == 0 and "heading 210, elevation 35" in capsys.readouterr().out
    from datetime import UTC, datetime

    from skywatch.imaging.sun import solar_position
    args = ["camera", "fit", "n1", "--lat", "52", "--lon", "5", "--size", "1920x1080", "--hfov", "66", *d]
    cam = CameraModel(200.0, 66.0, 1920, 50.0)
    for h in (10, 11, 12):
        p = solar_position(52, 5, datetime(2026, 6, 21, h, tzinfo=UTC))
        x, y = cam.project(p["azimuth_deg"], p["elevation_deg"])
        args += ["--sun", str(960 + x), str(540 + y), f"2026-06-21T{h}:00:00Z"]
    assert main(args) == 0
    c = json.loads((tmp_path / "cameras.json").read_text())["n1"]
    assert abs(c["heading_deg"] - 200) < 1 and abs(c["elevation_deg"] - 50) < 1

"""Camera evidence in matching: geometry, the likelihood ratio, and its limits."""

import math

import pytest

from skywatch.fusion.crossmodal import MAX_LL, CameraModel, camera_ll, sky_position
from skywatch.fusion.matcher import FusionParams, match_event
from skywatch.geo import destination
from skywatch.models import AcousticEvent, Station, Track, TrackPoint

ST = Station("cam-1", 52.0, 5.0)


def _track(icao, bearing, dist, alt=1500.0, speed=100.0, course=0.0, category="A3"):
    """Straight pass that is at (bearing, dist) when t = 1000."""
    lat, lon = destination(ST.lat, ST.lon, bearing, dist)
    return Track(icao, icao.upper(), category, [TrackPoint(t, *destination(lat, lon, course, (t - 1000) * speed), alt, speed, course)
                                                for t in range(880, 1121, 5)])


def _camera(cam, boxes, t=1000.0, size=(1920, 1080), dark=False):
    from dataclasses import asdict
    return {"t": t, "size": list(size), "dark": dark, "model": asdict(cam),
            "detections": [{"label": lb, "confidence": 0.8, "box_xyxy": b} for lb, b in boxes]}


def _box(cam, tr, t=1000.0, size=(1920, 1080), span=34.0):
    az, el, r = sky_position(tr, ST, t)
    x, y = cam.project(az, el)
    w = cam.focal_px * span / r
    return [size[0] / 2 + x - w / 2, size[1] / 2 + y - w / 6, size[0] / 2 + x + w / 2, size[1] / 2 + y + w / 6]


@pytest.mark.parametrize("cam", [CameraModel(90, 66, 1920, 0.0), CameraModel(350, 66, 1920, 40.0), CameraModel(10, 80, 1280, 70.0, 12.0)])
def test_project_and_direction_are_inverse(cam):
    for daz in (-20, 0, 15):
        for de in (-10, 0, 12):
            az, el = (cam.heading_deg + daz) % 360, cam.elevation_deg + de
            back = cam.direction(*cam.project(az, el))
            assert abs((back[0] - az + 180) % 360 - 180) < 1e-6 and back[1] == pytest.approx(el)


def test_projection_directions_make_sense():
    cam = CameraModel(90, 66, 1920, 30.0)
    assert cam.project(100, 30)[0] > 0 and cam.project(80, 30)[0] < 0     # further clockwise is further right
    assert cam.project(90, 40)[1] < 0 < cam.project(90, 20)[1]              # higher in the sky is higher in the picture
    assert cam.project(270, 0) is None                                      # behind the camera
    assert cam.direction(960, 0)[0] == pytest.approx(90 + math.degrees(math.atan2(960, cam.focal_px * math.cos(math.radians(30)))))


def test_box_where_the_aircraft_is_supports_it_and_empty_sky_counts_against_it():
    cam = CameraModel(90, 66, 1920, 30.0, sigma_deg=3.0)
    tr, far = _track("aaa111", 90, 2500), _track("bbb222", 270, 2500)
    ll, elsewhere = camera_ll(_camera(cam, [("aircraft", _box(cam, tr))]), ST, [tr, far])
    assert ll["aaa111"] > 1.5 and "bbb222" not in ll
    empty, other = camera_ll(_camera(cam, []), ST, [tr, far])
    assert -1.2 < empty["aaa111"] < -0.5 and abs(other) < 0.2
    assert camera_ll(_camera(cam, [], dark=True), ST, [tr])[0]["aaa111"] == pytest.approx(other)   # night proves nothing


def test_a_box_that_no_known_aircraft_explains_favours_an_unknown_source():
    cam = CameraModel(90, 66, 1920, 30.0, sigma_deg=3.0)
    tr = _track("aaa111", 90, 2500)
    wrong = [100, 100, 140, 115]
    ll, elsewhere = camera_ll(_camera(cam, [("aircraft", wrong)]), ST, [tr])
    assert ll["aaa111"] < -1.0 and elsewhere < -0.7
    # the same box is no evidence for an unknown source once a second aircraft explains it
    az, el = cam.direction((wrong[0] + wrong[2]) / 2 - 960, (wrong[1] + wrong[3]) / 2 - 540)
    dist = 1500 / math.tan(math.radians(el))
    both = camera_ll(_camera(cam, [("aircraft", _box(cam, _track("ccc333", az, dist)))]), ST, [tr, _track("ccc333", az, dist)])
    assert both[1] > elsewhere + 0.4 and both[0]["ccc333"] > 1.0


def test_too_small_to_find_is_not_evidence():
    cam = CameraModel(90, 66, 640, 5.0)
    ll, _ = camera_ll(_camera(cam, [], size=(640, 360)), ST, [_track("aaa111", 90, 20_000)])
    assert ll["aaa111"] == pytest.approx(math.log(1 / 0.9), abs=0.03)


def test_evidence_is_limited_even_with_absurd_input():
    cam = CameraModel(90, 66, 1920, 30.0, sigma_deg=0.5)
    tr = _track("aaa111", 90, 2500)
    for boxes in ([("aircraft", _box(cam, tr))] * 20, [("aircraft", [0, 0, 3, 3])] * 20, [("bird", [0, 0, 1920, 1080])]):
        ll, other = camera_ll(_camera(cam, boxes), ST, [tr])
        assert all(abs(v) <= MAX_LL for v in (*ll.values(), other))
    assert camera_ll({"t": 1.0, "size": [10, 10], "model": None, "detections": []}, ST, [tr]) == ({}, 0.0)
    assert camera_ll({"t": 1.0}, ST, [tr]) == ({}, 0.0)


def test_photo_is_compared_with_the_position_at_photo_time_not_when_the_sound_left():
    """At 5 km the sound is 15 s old and the aircraft has moved about 35 degrees across the sky since."""
    cam = CameraModel(90, 66, 1920, 15.0, sigma_deg=3.0)
    tr = _track("aaa111", 90, 5000, speed=220)
    now, then = _box(cam, tr, 1000.0), _box(cam, tr, 985.0)
    assert camera_ll(_camera(cam, [("aircraft", now)]), ST, [tr])[0]["aaa111"] > 1.5
    assert camera_ll(_camera(cam, [("aircraft", then)]), ST, [tr])[0]["aaa111"] < 0


def test_node_clock_error_is_taken_out():
    cam = CameraModel(90, 66, 1920, 15.0, sigma_deg=3.0)
    tr = _track("aaa111", 90, 4000, speed=220)
    seen = _camera(cam, [("aircraft", _box(cam, tr, 1000.0))], t=1012.0)   # clock runs 12 s ahead
    assert camera_ll(seen, ST, [tr], 12.0)[0]["aaa111"] > 1.5 > camera_ll(seen, ST, [tr], 0.0)[0]["aaa111"]


def test_camera_picks_between_two_aircraft_that_sound_alike():
    a, b = _track("aaa111", 80, 3000), _track("bbb222", 280, 3000)
    ev = AcousticEvent("e", "cam-1", 1009.8, {"jet": 0.9, "prop": 0.1})
    p = FusionParams()
    alone = match_event(ev, ST, [a, b], p)
    assert max(c.posterior for c in alone.candidates) < 0.6
    cam = CameraModel(270, 66, 1920, 30.0, sigma_deg=3.0)
    ev.camera = _camera(cam, [("aircraft", _box(cam, b, 1009.8))], t=1009.8)
    r = match_event(ev, ST, iter([a, b]), p)     # any iterable of tracks
    assert r.icao24 == "bbb222" and r.confidence > 0.85 and any("camera saw" in n for n in r.notes)
    p.use_camera = False
    assert match_event(ev, ST, [a, b], p).to_dict() == alone.to_dict()


def test_without_a_camera_nothing_changes():
    ev = AcousticEvent("e", "cam-1", 1009.8, {"jet": 0.9, "prop": 0.1})
    r = match_event(ev, ST, [_track("aaa111", 80, 3000)])
    assert all(c.ll_camera == 0 for c in r.candidates) and not any("camera" in n for n in r.notes)

import datetime as dt

import pytest
from fastapi.testclient import TestClient

from skywatch.cli import main
from skywatch.imaging.shadow import check, measure
from skywatch.imaging.sun import solar_position

AMS = (52.37, 4.90)
NOON = dt.datetime(2026, 6, 21, 11, 40, tzinfo=dt.UTC)  # roughly local solar noon in Amsterdam


def test_measure_overhead_points():
    # image "up" is north (reference line points straight up, bearing 0)
    m = measure((100, 100), (100, 200), object_top=(100, 0), ref_a=(0, 50), ref_b=(0, 0), ref_bearing_deg=0)
    assert m.shadow_azimuth_deg == 180.0          # shadow points down = south
    assert m.shadow_ratio == 1.0 and m.sun_elevation_deg == 45.0


def test_measure_rotated_reference():
    # reference line runs image-right and is known to point east (90): image up is north again
    m = measure((0, 0), (10, 0), ref_a=(0, 0), ref_b=(5, 0), ref_bearing_deg=90)
    assert m.shadow_azimuth_deg == 90.0 and m.sun_elevation_deg is None
    # same picture, but the reference actually points north: everything rotates by -90
    m = measure((0, 0), (10, 0), ref_a=(0, 0), ref_b=(5, 0), ref_bearing_deg=0)
    assert m.shadow_azimuth_deg == 0.0


def test_measure_rejects_degenerate():
    with pytest.raises(ValueError):
        measure((1, 1), (1, 1))


def test_check_consistent_with_true_sun():
    sp = solar_position(*AMS, NOON)
    r = check(*AMS, NOON, shadow_azimuth_deg=sp["shadow_azimuth_deg"], sun_elevation_deg=sp["elevation_deg"])
    assert r["consistent"] and r["delta"]["azimuth_deg"] == 0
    assert r["matching_windows_utc"] and r["matching_windows_utc"][0]["from"] <= NOON.isoformat() <= r["matching_windows_utc"][0]["to"]


def test_check_wrong_time_suggests_the_right_one():
    morning = dt.datetime(2026, 6, 21, 6, 0, tzinfo=dt.UTC)
    sp = solar_position(*AMS, morning)
    r = check(*AMS, NOON, shadow_azimuth_deg=sp["shadow_azimuth_deg"], sun_elevation_deg=sp["elevation_deg"])
    assert not r["consistent"] and "other times" in r["verdict"]
    best = dt.datetime.fromisoformat(r["best_fit_utc"])
    assert abs((best - morning).total_seconds()) <= 10 * 60


def test_check_night_and_validation():
    night = dt.datetime(2026, 12, 21, 23, 0, tzinfo=dt.UTC)
    assert "below the horizon" in check(*AMS, night, shadow_azimuth_deg=0)["verdict"]
    with pytest.raises(ValueError):
        check(*AMS, NOON)
    with pytest.raises(ValueError):
        check(*AMS, NOON, sun_elevation_deg=95)


def test_cli_shadow(capsys):
    sp = solar_position(*AMS, NOON)
    rc = main(["shadow", "--lat", "52.37", "--lon", "4.90", "--time", NOON.isoformat(),
               "--shadow-az", str(sp["shadow_azimuth_deg"])])
    assert rc == 0 and "consistent" in capsys.readouterr().out
    assert main(["shadow", "--lat", "52.37", "--lon", "4.90", "--time", NOON.isoformat(),
                 "--shadow-az", str((sp["shadow_azimuth_deg"] + 90) % 360)]) == 1


def test_api_shadow(tmp_path):
    from skywatch.dashboard.app import create_app
    from skywatch.sim.synthetic import generate
    c = TestClient(create_app(generate(seed=7), data_dir=tmp_path, brain_kind="scripted"))
    sp = solar_position(*AMS, NOON)
    # build image points: image up = north, so a shadow pointing at azimuth A goes (sin A, -cos A)
    import math
    a = math.radians(sp["shadow_azimuth_deg"])
    L = 100 / math.tan(math.radians(sp["elevation_deg"]))
    body = {"lat": AMS[0], "lon": AMS[1], "time": NOON.isoformat(), "object_base": [500, 500],
            "object_top": [500, 400], "shadow_tip": [500 + L * math.sin(a), 500 - L * math.cos(a)],
            "ref_a": [0, 100], "ref_b": [0, 0], "ref_bearing_deg": 0}
    r = c.post("/api/desk/shadow", json=body).json()
    assert r["consistent"], r
    assert abs(r["measurement"]["sun_elevation_deg"] - sp["elevation_deg"]) < 0.1
    assert c.post("/api/desk/shadow", json={"lat": 1, "lon": 1, "time": NOON.isoformat()}).status_code == 400
    assert c.post("/api/desk/shadow", json={"lat": 100, "lon": 1, "time": NOON.isoformat(), "shadow_azimuth_deg": 1}).status_code == 422

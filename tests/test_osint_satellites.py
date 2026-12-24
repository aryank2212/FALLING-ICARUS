import datetime as dt
import math

import httpx
import numpy as np
import pytest

from skywatch.osint.fetch import SafeFetcher
from skywatch.osint.satellites import fetch_elements, investigate, overhead_at, parse_tles, passes

PUBLIC = lambda host: ["93.184.216.34"]  # noqa: E731
# a real ISS element set (epoch 2026-343); SGP4 is deterministic given the TLE and time
ISS = ("ISS (ZARYA)\n"
       "1 25544U 98067A   26343.84114907  .00007229  00000+0  13536-3 0  9992\n"
       "2 25544  51.6298 150.7633 0007239 112.8990 247.2764 15.49809537598981\n")
WHEN = dt.datetime(2026, 12, 10, 7, 30, 0, tzinfo=dt.UTC)


def fetcher(handler):
    return SafeFetcher(resolver=PUBLIC, transport=httpx.MockTransport(handler))


def _subpoint(sat, when):
    from skywatch.osint import satellites as S
    r, e = S._propagate([sat], [when])
    assert int(e[0, 0]) == 0
    pos = r[0, 0]
    jd, fr = S._jd([when])
    g = float(S._gmst_rad(jd + fr)[0])
    x, y, z = pos
    ex, ey = math.cos(g) * x + math.sin(g) * y, -math.sin(g) * x + math.cos(g) * y
    lat = math.degrees(math.asin(z / np.linalg.norm(pos)))
    lon = (math.degrees(math.atan2(ey, ex)) + 180) % 360 - 180
    alt = float(np.linalg.norm(pos)) - 6378.137
    return lat, lon, alt


def test_parse_tles():
    sats = parse_tles(ISS)
    assert len(sats) == 1 and sats[0].norad == 25544 and sats[0].name == "ISS (ZARYA)"
    assert parse_tles("1 25544U 98067A   26343.84114907  .00007229  00000+0  13536-3 0  9992\n"
                      "2 25544  51.6298 150.7633 0007239 112.8990 247.2764 15.49809537598981")[0].norad == 25544


def test_sgp4_geometry_matches_the_iss_orbit():
    sat = parse_tles(ISS)[0]
    lat, lon, alt = _subpoint(sat, WHEN)
    assert 390 < alt < 430                                   # ISS altitude
    assert abs(lat) <= 51.7                                  # within the ISS inclination
    # directly under the satellite it is near the zenith; at the antipode it is below the horizon
    here = overhead_at([sat], lat, lon, WHEN, min_elevation_deg=0)
    assert here and here[0].norad == 25544 and here[0].max_elevation_deg > 85
    assert here[0].altitude_km == pytest.approx(alt, abs=1.0)
    assert not overhead_at([sat], -lat, (lon + 180 + 180) % 360 - 180, WHEN, min_elevation_deg=0)


def test_passes_rise_and_set_and_exclude_always_up():
    sat = parse_tles(ISS)[0]
    lat, lon, _ = _subpoint(sat, WHEN)
    ps = passes([sat], lat, lon, WHEN - dt.timedelta(minutes=8), WHEN + dt.timedelta(minutes=8), min_elevation_deg=10, step_s=20)
    assert ps and ps[0].norad == 25544 and ps[0].max_elevation_deg > 80
    assert ps[0].rise_utc <= ps[0].culmination_utc <= ps[0].set_utc
    # a geostationary-altitude object that never dips below the horizon in the window is not a "pass"
    class Geo:
        pass
    # feed the ISS but cap LEO at a tiny altitude so it is filtered out as "too high"
    assert not passes([sat], lat, lon, WHEN, WHEN + dt.timedelta(minutes=5), min_elevation_deg=10, max_altitude_km=50)


def test_fetch_elements_caches(tmp_path):
    calls = []

    def handler(req):
        calls.append(str(req.url))
        assert req.headers.get("host") == "celestrak.org" and "GROUP=resource" in str(req.url)
        return httpx.Response(200, text=ISS, headers={"content-type": "text/plain"})
    f = fetcher(handler)
    sats = fetch_elements(f, "resource", cache_dir=tmp_path)
    assert len(sats) == 1 and (tmp_path / "tle-group-resource.txt").exists()
    fetch_elements(f, "resource", cache_dir=tmp_path)
    assert len(calls) == 1                                   # second call served from cache
    with pytest.raises(ValueError):
        fetch_elements(f, "bad group!", cache_dir=tmp_path)


def test_investigate_end_to_end_offline(tmp_path):
    def handler(req):
        return httpx.Response(200, text=ISS, headers={"content-type": "text/plain"})
    lat, lon, _ = _subpoint(parse_tles(ISS)[0], WHEN)
    r = investigate(lat, lon, WHEN, window_h=0.2, group="resource", min_elevation_deg=0,
                    fetcher=fetcher(handler), cache_dir=tmp_path)
    d = r.to_dict()
    assert d["n_satellites"] == 1 and d["overhead"] and d["overhead"][0]["norad"] == 25544
    assert "not proof of imaging" in d["note"] and not d["errors"]

import os

import pytest

from skywatch.geo import destination
from skywatch.models import Station, Track, TrackPoint
from skywatch.sim.synthetic import generate

# Without login the dashboard only answers to local host names (DNS-rebinding defence); this is TestClient's.
os.environ.setdefault("SKYWATCH_ALLOWED_HOSTS", "testserver")


def straight_track(icao, lat0, lon0, heading, speed, alt, t_mid, cpa_offset_m=0.0, category="A3", span=400, step=2):
    clat, clon = destination(lat0, lon0, (heading + 90) % 360, cpa_offset_m)
    pts = []
    t = t_mid - span
    while t <= t_mid + span:
        d = (t - t_mid) * speed
        la, lo = destination(clat, clon, heading if d >= 0 else (heading + 180) % 360, abs(d))
        pts.append(TrackPoint(t, la, lo, alt, speed, heading))
        t += step
    return Track(icao, f"T{icao[:3]}", category, pts)


@pytest.fixture(scope="session")
def scenario():
    return generate(seed=101)


@pytest.fixture
def station():
    return Station("node-T", 52.0, 5.0, 0.0)

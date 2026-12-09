"""Small geodesy helpers. Local flat-earth (ENU) is accurate enough for the
<50 km ranges acoustic sensing cares about."""

from __future__ import annotations

import math

EARTH_R = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2, degrees clockwise from north."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def to_enu(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    """East/north metres of (lat, lon) relative to origin (lat0, lon0)."""
    e = math.radians(lon - lon0) * EARTH_R * math.cos(math.radians(lat0))
    n = math.radians(lat - lat0) * EARTH_R
    return e, n


def from_enu(e: float, n: float, lat0: float, lon0: float) -> tuple[float, float]:
    lat = lat0 + math.degrees(n / EARTH_R)
    lon = lon0 + math.degrees(e / (EARTH_R * math.cos(math.radians(lat0))))
    return lat, lon


def destination(lat: float, lon: float, bearing: float, dist_m: float) -> tuple[float, float]:
    e = dist_m * math.sin(math.radians(bearing))
    n = dist_m * math.cos(math.radians(bearing))
    return from_enu(e, n, lat, lon)


def angle_diff_deg(a: float, b: float) -> float:
    """Smallest signed difference a-b in degrees, in (-180, 180]."""
    d = (a - b + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def speed_of_sound(temp_c: float = 15.0) -> float:
    """Speed of sound in dry air, m/s (343 m/s at 20 C)."""
    return 331.3 * math.sqrt(1.0 + temp_c / 273.15)

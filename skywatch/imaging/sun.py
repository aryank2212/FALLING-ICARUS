"""Solar position (NOAA algorithm, ~0.1 deg accuracy). Used to test a claimed time
and place against shadow direction and length in a photo."""

from __future__ import annotations

import datetime as dt
import math


def solar_position(lat: float, lon: float, when: dt.datetime) -> dict[str, float | bool | None]:
    if when.tzinfo is None:
        raise ValueError("time must be timezone-aware (use UTC)")
    t = when.astimezone(dt.UTC)
    jd = t.timestamp() / 86400.0 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0
    l0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    c = (math.sin(math.radians(m)) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
         + math.sin(math.radians(2 * m)) * (0.019993 - 0.000101 * jc) + math.sin(math.radians(3 * m)) * 0.000289)
    lam = l0 + c - 0.00569 - 0.00478 * math.sin(math.radians(125.04 - 1934.136 * jc))
    eps0 = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    eps = eps0 + 0.00256 * math.cos(math.radians(125.04 - 1934.136 * jc))
    decl = math.degrees(math.asin(math.sin(math.radians(eps)) * math.sin(math.radians(lam))))
    y = math.tan(math.radians(eps / 2)) ** 2
    eot = 4 * math.degrees(y * math.sin(2 * math.radians(l0)) - 2 * e * math.sin(math.radians(m))
                           + 4 * e * y * math.sin(math.radians(m)) * math.cos(2 * math.radians(l0))
                           - 0.5 * y * y * math.sin(4 * math.radians(l0)) - 1.25 * e * e * math.sin(2 * math.radians(m)))
    minutes = t.hour * 60 + t.minute + t.second / 60
    tst = (minutes + eot + 4 * lon) % 1440
    ha = tst / 4 - 180 if tst / 4 >= 0 else tst / 4 + 180
    zen = math.degrees(math.acos(max(-1, min(1, math.sin(math.radians(lat)) * math.sin(math.radians(decl))
                                              + math.cos(math.radians(lat)) * math.cos(math.radians(decl)) * math.cos(math.radians(ha))))))
    elev = 90 - zen
    az = math.degrees(math.atan2(math.sin(math.radians(ha)),
                                 math.cos(math.radians(ha)) * math.sin(math.radians(lat))
                                 - math.tan(math.radians(decl)) * math.cos(math.radians(lat))))
    az = (az + 180) % 360
    shadow = 1 / math.tan(math.radians(elev)) if elev > 0.5 else None
    return {"azimuth_deg": round(az, 2), "elevation_deg": round(elev, 2),
            "shadow_azimuth_deg": round((az + 180) % 360, 2),
            "shadow_length_per_unit_height": round(shadow, 2) if shadow else None,
            "daylight": elev > -0.833}

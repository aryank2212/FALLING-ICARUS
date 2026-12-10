"""Satellite overpasses from public orbital elements (#57, adapted from God's Eye View, MIT).

Given a place and time, which satellites were (or will be) above the horizon? For OSINT this answers
"could an imaging satellite have seen this spot when the photo was taken?" and, for the airspace
view, "what is passing overhead now." It is a lead, never proof: being above the horizon is not the
same as imaging, and whether a given sensor collected is not public.

* Elements come from **CelesTrak** (`celestrak.org`, keyless, US-government-origin data) as TLEs,
  fetched through the SSRF-safe fetcher and cached. Groups: ``active`` (default), ``visual`` (bright),
  ``stations``, ``resource`` / ``planet`` / ``spire`` (Earth-imaging fleets), ``starlink`` ...
* Propagation is SGP4 (the ``sgp4`` library, Brandon Rhodes, MIT), vectorised in C over all satellites
  and all time steps (``SatrecArray``), so the whole active catalogue over a few hours is fast.
* Geometry: SGP4 gives TEME position; we rotate TEME -> ECEF by GMST, subtract the observer's WGS84
  position, and read elevation/azimuth/range in the local horizon frame. Accuracy is well under a
  degree for visibility — fine for "was it overhead", not for pointing an antenna.

No login, no API key, no element set is stored in the repo.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .fetch import SafeFetcher

CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php"
GROUPS = ("active", "visual", "stations", "resource", "planet", "spire", "starlink", "science", "geo", "last-30-days")
EARTH_IMAGING = ("resource", "planet", "spire")   # optical/SAR Earth-observation fleets
WGS84_A = 6378.137                                # km
WGS84_F = 1.0 / 298.257223563
E2 = WGS84_F * (2 - WGS84_F)
API_UA = "skywatch-osint/0.2 (open-source verification tool)"


@dataclass
class Sat:
    name: str
    norad: int
    line1: str
    line2: str
    group: str = ""


@dataclass
class Overpass:
    name: str
    norad: int
    max_elevation_deg: float
    culmination_utc: str
    rise_utc: str
    set_utc: str
    az_at_culmination_deg: float
    range_km: float
    altitude_km: float = 0.0
    group: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SatResult:
    lat: float
    lon: float
    source: str = "CelesTrak"
    n_satellites: int = 0
    overhead: list[dict[str, Any]] = field(default_factory=list)   # above the horizon at the instant
    passes: list[dict[str, Any]] = field(default_factory=list)     # pass windows over a time range
    note: str = ""
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- elements
def parse_tles(text: str) -> list[Sat]:
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    out: list[Sat] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            name, l1, l2 = f"NORAD {lines[i][2:7].strip()}", lines[i], lines[i + 1]
            i += 2
        elif i + 2 < len(lines) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            name, l1, l2 = lines[i].strip(), lines[i + 1], lines[i + 2]
            i += 3
        else:
            i += 1
            continue
        m = re.match(r"1 (\d{1,5})", l1)
        if m:
            out.append(Sat(name[:40], int(m.group(1)), l1, l2))
    return out


def fetch_elements(fetcher: SafeFetcher, group: str = "active", catnr: int | None = None,
                   cache_dir: Path | None = None, max_age_h: float = 6.0) -> list[Sat]:
    """TLEs from CelesTrak for a group (or one catalogue number), cached on disk by the hour."""
    f = fetcher.variant(timeout_s=30.0, max_bytes=20_000_000, user_agent=API_UA)
    if catnr is not None:
        url = f"{CELESTRAK}?CATNR={int(catnr)}&FORMAT=tle"
        key = f"catnr-{int(catnr)}"
    else:
        if not re.fullmatch(r"[a-z0-9-]{2,20}", group):
            raise ValueError(f"bad group {group!r}")
        url = f"{CELESTRAK}?GROUP={group}&FORMAT=tle"
        key = f"group-{group}"
    cache = (cache_dir / f"tle-{key}.txt") if cache_dir else None
    if cache and cache.exists() and (dt.datetime.now().timestamp() - cache.stat().st_mtime) < max_age_h * 3600:
        return parse_tles(cache.read_text())
    r = f.get(url, accept="text/plain")
    if r.status != 200 or not r.body:
        raise LookupError(f"CelesTrak HTTP {r.status}")
    text = r.body.decode("utf-8", errors="replace")
    if "Invalid query" in text or "No GP data" in text:
        raise LookupError(f"CelesTrak: no data for {key}")
    sats = parse_tles(text)
    if cache and sats:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text)
    return sats


# ---------------------------------------------------------------- geometry
def _gmst_rad(jd_ut1: np.ndarray) -> np.ndarray:
    """Greenwich mean sidereal time (IAU 1982), radians, for an array of Julian dates."""
    t = (jd_ut1 - 2451545.0) / 36525.0
    sec = 67310.54841 + (876600 * 3600 + 8640184.812866) * t + 0.093104 * t ** 2 - 6.2e-6 * t ** 3
    return np.radians((sec % 86400) / 240.0 % 360.0)


def _observer_ecef(lat: float, lon: float, alt_km: float = 0.0) -> np.ndarray:
    la, lo = math.radians(lat), math.radians(lon)
    n = WGS84_A / math.sqrt(1 - E2 * math.sin(la) ** 2)
    return np.array([(n + alt_km) * math.cos(la) * math.cos(lo),
                     (n + alt_km) * math.cos(la) * math.sin(lo),
                     (n * (1 - E2) + alt_km) * math.sin(la)])


def _look_angles(teme: np.ndarray, jd_ut1: np.ndarray, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TEME positions (..., 3) at Julian dates jd_ut1 -> (elevation_deg, azimuth_deg, range_km) seen from lat/lon."""
    g = _gmst_rad(jd_ut1)
    cg, sg = np.cos(g), np.sin(g)
    x, y, z = teme[..., 0], teme[..., 1], teme[..., 2]
    ex = cg * x + sg * y          # TEME -> ECEF (rotate by GMST about Z; polar motion ignored)
    ey = -sg * x + cg * y
    ez = z
    obs = _observer_ecef(lat, lon)
    rx, ry, rz = ex - obs[0], ey - obs[1], ez - obs[2]
    la, lo = math.radians(lat), math.radians(lon)
    sla, cla, slo, clo = math.sin(la), math.cos(la), math.sin(lo), math.cos(lo)
    east = -slo * rx + clo * ry
    north = -sla * clo * rx - sla * slo * ry + cla * rz
    up = cla * clo * rx + cla * slo * ry + sla * rz
    rng = np.sqrt(rx ** 2 + ry ** 2 + rz ** 2)
    el = np.degrees(np.arcsin(np.clip(up / rng, -1, 1)))
    az = (np.degrees(np.arctan2(east, north)) + 360) % 360
    return el, az, rng


def _jd(times: list[dt.datetime]) -> tuple[np.ndarray, np.ndarray]:
    from sgp4.api import jday
    jd = np.empty(len(times))
    fr = np.empty(len(times))
    for i, t in enumerate(times):
        t = t.astimezone(dt.UTC)
        jd[i], fr[i] = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
    return jd, fr


def _propagate(sats: list[Sat], times: list[dt.datetime]) -> tuple[np.ndarray, np.ndarray]:
    """-> (positions (nsat, ntime, 3) TEME km, error codes (nsat, ntime)). Bad elements are dropped by the caller."""
    from sgp4.api import Satrec, SatrecArray
    recs = []
    ok = []
    for s in sats:
        try:
            recs.append(Satrec.twoline2rv(s.line1, s.line2))
            ok.append(True)
        except (ValueError, RuntimeError):
            ok.append(False)
    jd, fr = _jd(times)
    e, r, _v = SatrecArray(recs).sgp4(jd, fr)
    return r, e


def overhead_at(sats: list[Sat], lat: float, lon: float, when: dt.datetime, min_elevation_deg: float = 10.0) -> list[Overpass]:
    """Satellites above ``min_elevation_deg`` at one instant (e.g. the moment a photo was taken)."""
    when = when if when.tzinfo else when.replace(tzinfo=dt.UTC)
    r, e = _propagate(sats, [when])
    jd, fr = _jd([when])
    el, az, rng = _look_angles(r[:, 0, :], jd + fr, lat, lon)
    out = []
    iso = when.astimezone(dt.UTC).isoformat()
    alt = np.linalg.norm(r[:, 0, :], axis=1) - WGS84_A
    for i, s in enumerate(sats):
        if e[i, 0] == 0 and el[i] >= min_elevation_deg:
            out.append(Overpass(s.name, s.norad, round(float(el[i]), 1), iso, iso, iso, round(float(az[i]), 1),
                                round(float(rng[i]), 1), round(float(alt[i]), 1), group=s.group))
    return sorted(out, key=lambda o: -o.max_elevation_deg)


def passes(sats: list[Sat], lat: float, lon: float, start: dt.datetime, end: dt.datetime,
           min_elevation_deg: float = 20.0, step_s: int = 30, max_altitude_km: float | None = 2000.0) -> list[Overpass]:
    """Pass windows over [start, end] where a satellite rises above ``min_elevation_deg``, rises and sets
    (so geostationary objects that are permanently above the horizon are not reported as passes). By
    default only LEO (``max_altitude_km`` 2000 km), where imaging satellites live."""
    start = start if start.tzinfo else start.replace(tzinfo=dt.UTC)
    end = end if end.tzinfo else end.replace(tzinfo=dt.UTC)
    n = max(2, int((end - start).total_seconds() / step_s) + 1)
    times = [start + dt.timedelta(seconds=i * step_s) for i in range(n)]
    r, e = _propagate(sats, times)
    jd, fr = _jd(times)
    jdt = jd + fr
    alt = np.linalg.norm(r, axis=2) - WGS84_A      # (nsat, ntime)
    out: list[Overpass] = []
    for i, s in enumerate(sats):
        el, az, rng = _look_angles(r[i], jdt, lat, lon)
        el = np.where(e[i] == 0, el, -90.0)
        above = el >= min_elevation_deg
        if not above.any():
            continue
        edges = np.diff(above.astype(int))
        starts = list(np.where(edges == 1)[0] + 1)
        ends = list(np.where(edges == -1)[0] + 1)
        open_start, open_end = above[0], above[-1]
        if open_start:
            starts = [0, *starts]
        if open_end:
            ends = [*ends, len(above)]
        for a, b in zip(starts, ends):
            if a == 0 and b == len(above) and open_start and open_end:
                continue                            # above the whole window: not a pass (GEO/MEO)
            k = a + int(np.argmax(el[a:b]))
            a_alt = float(alt[i, k])
            if max_altitude_km is not None and a_alt > max_altitude_km:
                continue
            out.append(Overpass(s.name, s.norad, round(float(el[k]), 1), times[k].isoformat(),
                                times[a].isoformat(), times[min(b, len(times) - 1)].isoformat(),
                                round(float(az[k]), 1), round(float(rng[k]), 1), round(a_alt, 1), group=s.group))
    return sorted(out, key=lambda o: o.rise_utc)


def fetch_groups(fetcher: SafeFetcher, groups: list[str], cache_dir: Path | None = None) -> list[Sat]:
    """Several CelesTrak groups ("imaging" expands to the Earth-observation fleets), de-duplicated by NORAD id."""
    want: list[str] = []
    for g in groups:
        want += list(EARTH_IMAGING) if g == "imaging" else [g]
    seen: dict[int, Sat] = {}
    errs = []
    for g in dict.fromkeys(want):
        try:
            for s in fetch_elements(fetcher, g, cache_dir=cache_dir):
                s.group = g
                seen.setdefault(s.norad, s)
        except (LookupError, ValueError, OSError) as ex:
            errs.append(f"{g}: {type(ex).__name__}")
    if not seen and errs:
        raise LookupError("; ".join(errs))
    return list(seen.values())


def investigate(lat: float, lon: float, when: dt.datetime | None = None, window_h: float = 0.0,
                group: str = "imaging", min_elevation_deg: float = 10.0, fetcher: SafeFetcher | None = None,
                cache_dir: str | Path | None = None) -> SatResult:
    """Overhead at ``when`` (default now), and optional passes over +-``window_h`` hours. ``group`` may be
    comma-separated; "imaging" expands to the Earth-observation fleets (resource, planet, spire)."""
    when = (when or dt.datetime.now(dt.UTC))
    when = when if when.tzinfo else when.replace(tzinfo=dt.UTC)
    res = SatResult(round(lat, 5), round(lon, 5), n_satellites=0)
    try:
        sats = fetch_groups(fetcher or SafeFetcher(), [g.strip() for g in group.split(",") if g.strip()],
                            cache_dir=Path(cache_dir) if cache_dir else None)
    except (LookupError, ValueError, OSError) as ex:
        res.errors.append(f"elements: {type(ex).__name__}: {ex}")
        return res
    res.n_satellites = len(sats)
    res.note = (f"{len(sats)} satellites from CelesTrak ({group}). Above the horizon is a chance to observe, "
                "not proof of imaging; sensor tasking and collection are not public.")
    res.overhead = [o.to_dict() for o in overhead_at(sats, lat, lon, when, min_elevation_deg)]
    if window_h > 0:
        res.passes = [o.to_dict() for o in passes(sats, lat, lon, when - dt.timedelta(hours=window_h),
                                                  when + dt.timedelta(hours=window_h),
                                                  min_elevation_deg=max(min_elevation_deg, 20.0))]
    return res

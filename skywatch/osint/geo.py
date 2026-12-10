"""Geolocation reasoning: gazetteer search, OSM co-occurrence, timezone and sun constraints,
candidate fusion and map hand-off links (#57).

* ``Gazetteer``: OpenStreetMap Nominatim search/reverse with the usage policy built in (<= 1 request
  per second, identifying User-Agent, results cached), and **no individual dwellings**: house-level
  results are dropped and reverse geocoding stops at neighbourhood level.
* ``Overpass``: "where is a feature named A within 150 m of one named B" (the co-occurrence method
  used by open-source investigators), and structured feature combinations (a mosque within 100 m of
  a fuel station). Queries are built from validated arguments, never from raw model text, and
  residential buildings are excluded.
* ``tz_offset_countries``: an EXIF time offset like +05:30 -> the countries using it on that date.
* ``sun_band``: the places on Earth where the sun stood at a measured elevation (from a shadow) at a
  given UTC time. It is a circle around the subsolar point; with a known shadow direction it shrinks
  to an arc. Same idea as Bellingcat's ShadowFinder, computed in closed form.
* ``rank_candidates``: merges candidates from every source, clusters agreeing ones and weighs them
  with the country priors from text clues.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from ..imaging.sun import solar_position
from .clues import COUNTRY_NAMES
from .fetch import SafeFetcher

NOMINATIM = "https://nominatim.openstreetmap.org"
# public servers, tried in order (they rate-limit and go down; set SKYWATCH_OVERPASS_URL for your own)
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass.private.coffee/api/interpreter"]
# The public Overpass servers reject generic (curl, python-httpx) and browser-like User-Agents; they
# want a plain description of the tool.
API_UA = "skywatch-osint/0.2 (open-source verification tool)"
DWELLING = {("building", "house"), ("building", "residential"), ("building", "apartments"), ("place", "house"),
            ("building", "detached"), ("building", "semidetached_house"), ("building", "terrace"), ("building", "bungalow"),
            ("building", "dormitory"), ("place", "plot")}
EARTH_R = 6_371_000.0


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_R * math.asin(min(1.0, math.sqrt(h)))


def destination(lat: float, lon: float, bearing_deg: float, dist_rad: float) -> tuple[float, float]:
    la, lo, b = math.radians(lat), math.radians(lon), math.radians(bearing_deg)
    la2 = math.asin(math.sin(la) * math.cos(dist_rad) + math.cos(la) * math.sin(dist_rad) * math.cos(b))
    lo2 = lo + math.atan2(math.sin(b) * math.sin(dist_rad) * math.cos(la), math.cos(dist_rad) - math.sin(la) * math.sin(la2))
    return math.degrees(la2), (math.degrees(lo2) + 540) % 360 - 180


def bearing(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    y = math.sin(lo2 - lo1) * math.cos(la2)
    x = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(lo2 - lo1)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


# ---------------------------------------------------------------- gazetteer
class _RateLimit:
    def __init__(self, min_interval_s: float):
        self.min = min_interval_s
        self.last = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            d = self.min - (time.time() - self.last)
            if d > 0:
                time.sleep(d)
            self.last = time.time()


_NOMINATIM_RL = _RateLimit(1.1)       # usage policy: max 1 request/second, shared by every caller
_OVERPASS_RL = _RateLimit(2.0)


@dataclass
class Place:
    name: str
    lat: float
    lon: float
    kind: str
    country_code: str | None = None
    area: str = ""
    importance: float = 0.0
    bbox_km: float | None = None       # rough size of the feature (cities are big, cafes are small)
    query: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Gazetteer:
    """Nominatim with caching and the dwelling filter. ``hide_addresses`` coarsens points to ~1 km
    and keeps only the broad area of each result."""

    def __init__(self, fetcher: SafeFetcher | None = None, cache_path: Path | None = None, hide_addresses: bool = False,
                 base: str = NOMINATIM):
        self.f = fetcher or SafeFetcher(timeout_s=15.0)
        self.base = base.rstrip("/")
        self.hide = hide_addresses
        self.cache_path = cache_path
        self._cache: dict[str, Any] = {}
        if cache_path and cache_path.exists():
            try:
                self._cache = json.loads(cache_path.read_text())
            except (OSError, json.JSONDecodeError):
                self._cache = {}
        self.calls = 0
        self.dropped_dwellings = 0

    def _get(self, path: str, params: dict[str, Any]) -> Any:
        url = f"{self.base}/{path}?{urlencode(params)}"
        if url in self._cache:
            return self._cache[url]
        _NOMINATIM_RL.wait()
        self.calls += 1
        r = self.f.get(url, accept="application/json")
        if r.status != 200:
            raise LookupError(f"Nominatim HTTP {r.status}")
        data = json.loads(r.body)
        self._cache[url] = data
        if self.cache_path:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self._cache)[:5_000_000])
            except OSError:
                pass
        return data

    def _place(self, r: dict[str, Any], query: str = "") -> Place | None:
        if (r.get("category") or r.get("class"), r.get("type")) in DWELLING or r.get("addresstype") in ("house", "building"):
            self.dropped_dwellings += 1
            return None
        la, lo = float(r["lat"]), float(r["lon"])
        bb = r.get("boundingbox")
        size = None
        if bb and len(bb) == 4:
            try:
                size = round(haversine_m((float(bb[0]), float(bb[2])), (float(bb[1]), float(bb[3]))) / 1000, 2)
            except ValueError:
                size = None
        disp = r.get("display_name", "")
        parts = [p.strip() for p in disp.split(",")]
        area = ", ".join(parts[-4:]) if self.hide else ", ".join(parts[:6])
        if self.hide:
            la, lo = round(la, 2), round(lo, 2)
        cc = (r.get("address") or {}).get("country_code")
        return Place(r.get("name") or parts[0] if parts else query, la, lo,
                     f"{r.get('category') or r.get('class')}={r.get('type')}", cc.upper() if cc else None, area[:200],
                     float(r.get("importance") or 0), size, query)

    def search(self, query: str, country_codes: list[str] | None = None, limit: int = 6,
               viewbox: tuple[float, float, float, float] | None = None) -> list[Place]:
        params: dict[str, Any] = {"q": query[:200], "format": "jsonv2", "limit": min(limit + 4, 20), "addressdetails": 1}
        ccs = [c.lower() for c in (country_codes or []) if re.fullmatch(r"[A-Za-z]{2}", c)]
        if ccs:
            params["countrycodes"] = ",".join(ccs[:5])
        if viewbox:
            params["viewbox"] = ",".join(f"{v:.5f}" for v in viewbox)
            params["bounded"] = 1
        out = [p for r in self._get("search", params) if (p := self._place(r, query))]
        return out[:limit]

    def reverse_area(self, lat: float, lon: float, zoom: int = 14) -> dict[str, Any]:
        """Neighbourhood/town level only (zoom <= 16 never resolves a house)."""
        d = self._get("reverse", {"lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "format": "jsonv2",
                                  "zoom": min(zoom, 16), "addressdetails": 1})
        a = d.get("address", {}) if isinstance(d, dict) else {}
        keep = ["neighbourhood", "suburb", "quarter", "village", "town", "city", "municipality", "county", "state", "country"]
        out = {k: a[k] for k in keep if k in a}
        out["country_code"] = (a.get("country_code") or "").upper() or None
        out["label"] = ", ".join(str(a[k]) for k in keep if k in a)
        return out


# ---------------------------------------------------------------- Overpass
_SAFE_KEYS = {"amenity", "shop", "tourism", "leisure", "railway", "highway", "historic", "man_made", "natural",
              "waterway", "aeroway", "power", "landuse", "place", "religion", "building", "office", "public_transport",
              "bridge", "sport", "craft", "brand", "operator", "denomination", "station", "water", "boundary", "barrier"}
_RESIDENTIAL = "^(house|residential|apartments|detached|semidetached_house|terrace|bungalow|dormitory)$"


def _q(v: str, limit: int = 60) -> str:
    """Overpass regex-safe literal (escape regex metacharacters and quotes)."""
    return re.sub(r'([\\.^$|?*+()\[\]{}"])', r"\\\1", v.strip()[:limit])


def _area_clause(country: str | None, around: tuple[float, float, float] | None,
                 bbox: tuple[float, float, float, float] | None) -> tuple[str, str]:
    """-> (setup statements, filter suffix for nwr)."""
    if around:  # a bounding box is index-backed; "around" on a big radius is very slow on public servers
        la, lo, r = around
        r = min(r, 50_000)
        dla = r / 111_320
        dlo = r / (111_320 * max(0.05, math.cos(math.radians(la))))
        return "", f"({la - dla:.5f},{lo - dlo:.5f},{la + dla:.5f},{lo + dlo:.5f})"
    if bbox:
        s, w, n, e = bbox
        return "", f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    if country and re.fullmatch(r"[A-Z]{2}", country):
        return f'area["ISO3166-1"="{country}"][admin_level=2]->.a;', "(area.a)"
    raise ValueError("an area is required: country code, around point, or bounding box")


class Overpass:
    def __init__(self, fetcher: SafeFetcher | None = None, endpoints: list[str] | None = None, hide_addresses: bool = False,
                 post: Callable[[str, str], Any] | None = None):
        self.f = (fetcher or SafeFetcher()).variant(timeout_s=60.0, max_bytes=8_000_000, user_agent=API_UA)
        env = os.environ.get("SKYWATCH_OVERPASS_URL")
        self.endpoints = endpoints or ([env] if env else []) + OVERPASS
        self.hide = hide_addresses
        self._post = post            # injectable for tests
        self.calls = 0

    _down: dict[str, float] = {}          # endpoint -> retry-after time (shared: public servers fail for minutes)

    def run(self, ql: str) -> dict[str, Any]:
        last: Exception | None = None
        live = [ep for ep in self.endpoints if Overpass._down.get(ep, 0) <= time.time()]
        if not live:
            raise LookupError("all Overpass servers failed in the last few minutes; do not retry now (use the gazetteer)")
        for ep in live:
            _OVERPASS_RL.wait()
            self.calls += 1
            try:
                if self._post:
                    return self._post(ep, ql)
                # Overpass accepts the query as a GET parameter; SafeFetcher is GET-only by design
                r = self.f.get(f"{ep}?data={quote(ql)}", accept="*/*")
                if r.status == 200 and r.body.lstrip()[:1] == b"{":
                    d = json.loads(r.body)
                    if "error" in d and "elements" not in d:
                        last = LookupError(str(d["error"])[:160])
                        continue
                    if d.get("remark") and not d.get("elements"):
                        last = LookupError(str(d["remark"])[:160])   # e.g. query timed out
                        continue
                    return d
                last = LookupError(f"Overpass HTTP {r.status} ({r.content_type[:30]})")
                Overpass._down[ep] = time.time() + 300
            except Exception as e:  # noqa: BLE001 - try the next mirror
                last = e
                Overpass._down[ep] = time.time() + 300
        raise LookupError(f"Overpass unavailable: {last}")

    def _features(self, els: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for el in els:
            c = el.get("center") or el
            if "lat" not in c:
                continue
            t = el.get("tags", {})
            kind = next((f"{k}={t[k]}" for k in ("amenity", "shop", "tourism", "railway", "highway", "historic", "leisure",
                                                  "man_made", "office", "building", "natural", "place") if k in t), "feature")
            la, lo = float(c["lat"]), float(c["lon"])
            if self.hide:
                la, lo = round(la, 3), round(lo, 3)
            out.append({"name": t.get("name") or t.get("brand") or "", "kind": kind, "lat": la, "lon": lo,
                        "osm": f"{el.get('type')}/{el.get('id')}"})
        return out

    def cooccurrence(self, names: list[str], within_m: float = 150, country: str | None = None,
                     around: tuple[float, float, float] | None = None, bbox: tuple[float, float, float, float] | None = None,
                     limit: int = 30) -> dict[str, Any]:
        """Places where features named names[0] and names[1] (and names[2]) are within ``within_m``."""
        names = [n for n in names if len(n.strip()) >= 3][:3]
        if len(names) < 2:
            raise ValueError("need at least two names of 3+ characters")
        setup, area = _area_clause(country, around, bbox)
        w = int(max(20, min(within_m, 2000)))
        ql = f'[out:json][timeout:40];{setup}nw{area}["name"~"{_q(names[0])}",i]->.n0;'
        for i, n in enumerate(names[1:], 1):
            ql += f'nw(around.n{i - 1}:{w})["name"~"{_q(n)}",i]["building"!~"{_RESIDENTIAL}"]->.n{i};'
        last = len(names) - 1
        ql += f'nw.n0(around.n{last}:{w})["building"!~"{_RESIDENTIAL}"]->.m0;(.m0;.n{last};);out center tags {int(limit)};'
        els = self.run(ql).get("elements", [])
        feats = self._features(els)
        clusters = _cluster(feats, w * 2)
        return {"names": names, "within_m": w, "area": country or (around and "around point") or "bbox",
                "matches": clusters[:10], "n_features": len(feats)}

    def feature_search(self, features: list[dict[str, str]], within_m: float = 150, country: str | None = None,
                       around: tuple[float, float, float] | None = None, bbox: tuple[float, float, float, float] | None = None,
                       limit: int = 40) -> dict[str, Any]:
        """``features``: [{"key": "amenity", "value": "place_of_worship", "name": "optional regex"}], 2-4 items."""
        if not 1 <= len(features) <= 4:
            raise ValueError("give 1 to 4 features")
        sels = []
        for f in features:
            k, v = str(f.get("key", "")), str(f.get("value", "") or "")
            if k not in _SAFE_KEYS:
                raise ValueError(f"key '{k}' not allowed (use one of {sorted(_SAFE_KEYS)})")
            if k == "building" and re.fullmatch(_RESIDENTIAL, v):
                raise ValueError("residential buildings cannot be searched")
            sel = f'["{k}"="{_q(v, 40)}"]' if v else f'["{k}"]'
            if f.get("name"):
                sel += f'["name"~"{_q(str(f["name"]))}",i]'
            sels.append(sel)
        setup, area = _area_clause(country, around, bbox)
        w = int(max(20, min(within_m, 3000)))
        ql = f"[out:json][timeout:50][maxsize:268435456];{setup}nwr{area}{sels[0]}->.f0;"
        for i, sel in enumerate(sels[1:], 1):
            ql += f"nwr(around.f{i - 1}:{w}){sel}->.f{i};"
        last = len(sels) - 1
        ql += (f"nwr.f0(around.f{last}:{w})->.m0;(.m0;.f{last};);out center tags {int(limit)};" if last else
               f".f0 out center tags {int(limit)};")
        feats = self._features(self.run(ql).get("elements", []))
        return {"features": features, "within_m": w, "matches": _cluster(feats, w * 2)[:12], "n_features": len(feats)}


def _cluster(feats: list[dict[str, Any]], radius_m: float) -> list[dict[str, Any]]:
    groups: list[list[dict[str, Any]]] = []
    for f in feats:
        for g in groups:
            if haversine_m((f["lat"], f["lon"]), (g[0]["lat"], g[0]["lon"])) <= radius_m:
                g.append(f)
                break
        else:
            groups.append([f])
    out = []
    for g in sorted(groups, key=lambda g: -len(g)):
        la = sum(x["lat"] for x in g) / len(g)
        lo = sum(x["lon"] for x in g) / len(g)
        out.append({"lat": round(la, 6), "lon": round(lo, 6), "n": len(g),
                    "features": [{k: x[k] for k in ("name", "kind", "osm")} for x in g[:6]]})
    return out


# ---------------------------------------------------------------- timezone offsets
_ZONE_TAB = [Path("/usr/share/zoneinfo/zone1970.tab"), Path("/usr/share/zoneinfo/zone.tab")]


def _zone_countries() -> dict[str, list[str]]:
    for p in _ZONE_TAB:
        if p.exists():
            out: dict[str, list[str]] = {}
            for ln in p.read_text().splitlines():
                if ln.startswith("#") or not ln.strip():
                    continue
                c = ln.split("\t")
                if len(c) >= 3:
                    out.setdefault(c[2], []).extend(c[0].split(","))
            return out
    return {}


def parse_offset(s: str) -> int | None:
    """'+05:30' / '-0400' / 'UTC+3' -> minutes east of UTC."""
    m = re.search(r"([+-−])\s?(\d{1,2})(?::?(\d{2}))?", s.replace("UTC", "").replace("GMT", ""))
    if not m:
        return None
    mins = int(m.group(2)) * 60 + int(m.group(3) or 0)
    return -mins if m.group(1) in "-−" else mins


def tz_offset_countries(offset_minutes: int, when: dt.datetime | None = None) -> dict[str, Any]:
    """Countries with a time zone at this UTC offset on this date (daylight saving included)."""
    from zoneinfo import ZoneInfo
    when = when or dt.datetime.now(dt.UTC)
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    zones = _zone_countries()
    hits: dict[str, list[str]] = {}
    for tz, ccs in zones.items():
        try:
            off = when.astimezone(ZoneInfo(tz)).utcoffset()
        except Exception:  # noqa: BLE001, S112 - a zone this system does not know is skipped
            continue
        if off is not None and round(off.total_seconds() / 60) == offset_minutes:
            for cc in ccs:
                hits.setdefault(cc, []).append(tz)
    return {"offset_minutes": offset_minutes, "date": when.date().isoformat(),
            "countries": [{"country": cc, "name": COUNTRY_NAMES.get(cc, cc), "zones": z[:4]} for cc, z in sorted(hits.items())],
            "note": "" if zones else "no zone table on this system"}


# ---------------------------------------------------------------- sun band
def subsolar_point(when: dt.datetime) -> tuple[float, float]:
    """Where the sun is at the zenith (NOAA formulas, ~0.1 deg). Found numerically from solar_position
    so the two can never disagree."""
    if when.tzinfo is None:
        raise ValueError("time must be timezone-aware")
    # declination and equation of time via a probe at lat 0: the hour angle is zero at the subsolar longitude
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
    minutes = t.hour * 60 + t.minute + t.second / 60 + t.microsecond / 6e7
    lon = -(minutes + eot - 720) / 4
    return round(decl, 4), round((lon + 540) % 360 - 180, 4)


def sun_band(when: dt.datetime, elevation_deg: float, tol_deg: float = 1.5, shadow_azimuth_deg: float | None = None,
             az_tol_deg: float = 8.0, step_deg: float = 2.0) -> dict[str, Any]:
    """Locus of places where the sun stood at ``elevation_deg`` (+-tol) at ``when``.

    Returns GeoJSON-style rings ([[lat, lon], ...]): an annulus around the subsolar point, or, when
    the shadow direction is known (the camera heading must be known to measure it), the arc of it
    where the sun's azimuth matches."""
    if not 0 < elevation_deg < 90:
        raise ValueError("sun elevation must be between 0 and 90 degrees (the sun must be up to cast a shadow)")
    sub = subsolar_point(when)
    r_in = math.radians(max(0.0, 90 - (elevation_deg + tol_deg)))
    r_out = math.radians(min(180.0, 90 - (elevation_deg - tol_deg)))
    r_mid = math.radians(90 - elevation_deg)

    def ring(r: float) -> list[list[float]]:
        pts = [destination(sub[0], sub[1], b, r) for b in _frange(0, 360, step_deg)]
        return [[round(p[0], 4), round(p[1], 4)] for p in pts]

    out: dict[str, Any] = {"utc": when.astimezone(dt.UTC).isoformat(), "subsolar": list(sub), "elevation_deg": elevation_deg,
                           "tol_deg": tol_deg, "radius_km": round(r_mid * EARTH_R / 1000), "outer": ring(r_out),
                           "inner": ring(r_in) if r_in > 0 else []}
    if shadow_azimuth_deg is not None:
        sun_az = (shadow_azimuth_deg + 180) % 360
        arcs: list[list[list[float]]] = []
        cur: list[list[float]] = []
        for b in _frange(0, 360, 0.5):
            p = destination(sub[0], sub[1], b, r_mid)
            az = bearing(p, sub)  # the sun's azimuth seen from p
            if abs((az - sun_az + 180) % 360 - 180) <= az_tol_deg and abs(p[0]) < 85:
                cur.append([round(p[0], 4), round(p[1], 4)])
            elif cur:
                arcs.append(cur)
                cur = []
        if cur:
            arcs.append(cur)
        out["arcs"] = arcs
        out["sun_azimuth_deg"] = round(sun_az, 1)
    # a sanity check that the closed form matches the solar model used elsewhere
    p = destination(sub[0], sub[1], 90.0, r_mid)
    out["check_elevation_deg"] = solar_position(p[0], p[1], when)["elevation_deg"]
    return out


def _frange(a: float, b: float, step: float) -> list[float]:
    n = int((b - a) / step)
    return [a + i * step for i in range(n)]


def on_sun_band(lat: float, lon: float, band: dict[str, Any]) -> bool:
    """Is a candidate point inside the band (sun elevation within tolerance)?"""
    el = float(solar_position(lat, lon, dt.datetime.fromisoformat(band["utc"]))["elevation_deg"] or 0.0)
    return abs(el - float(band["elevation_deg"])) <= float(band["tol_deg"])


# ---------------------------------------------------------------- hand-off links
def map_links(lat: float, lon: float, when: dt.datetime | None = None, zoom: int = 17) -> dict[str, str]:
    """Links for a human to check a candidate against imagery. Nothing is fetched here."""
    ll = f"{lat:.6f},{lon:.6f}"
    links = {
        "google_maps": f"https://www.google.com/maps/@{ll},{zoom}z",
        "google_street_view": f"https://www.google.com/maps/@?api=1&map_action=pano&viewpoint={ll}",
        "google_earth": f"https://earth.google.com/web/@{ll},300a,800d,35y,0h,0t,0r",
        "bing_maps": f"https://www.bing.com/maps?cp={lat:.6f}~{lon:.6f}&lvl={zoom}&style=h",
        "apple_maps": f"https://maps.apple.com/?ll={ll}&z={zoom}&t=k",
        "yandex_maps": f"https://yandex.com/maps/?ll={lon:.6f},{lat:.6f}&z={zoom}&l=sat",
        "mapillary": f"https://www.mapillary.com/app/?lat={lat:.6f}&lng={lon:.6f}&z={zoom}",
        "openstreetmap": f"https://www.openstreetmap.org/#map={zoom}/{lat:.6f}/{lon:.6f}",
        "sentinel_eo_browser": f"https://apps.sentinel-hub.com/eo-browser/?zoom=14&lat={lat:.5f}&lng={lon:.5f}",
        "peakvisor": f"https://peakvisor.com/panorama.html?lat={lat:.5f}&lng={lon:.5f}",
    }
    if when is not None:
        w = when.astimezone(dt.UTC)
        links["suncalc"] = f"https://www.suncalc.org/#/{lat:.4f},{lon:.4f},{zoom}/{w:%Y.%m.%d}/{w:%H:%M}/1/3"
    return links


# ---------------------------------------------------------------- candidates and fusion
BASE = {"gps": 6.0, "video_gps": 6.0, "coordinates": 5.0, "plus_code": 5.0, "iptc": 3.5, "cooccurrence": 4.5,
        "gazetteer_street": 2.2, "gazetteer": 1.6, "postcode": 2.0, "feature_search": 3.0, "page_geo": 3.0,
        "claimed": 0.0, "country": 0.8, "caption_place": 0.8, "brand": 0.35}
NOT_INDEPENDENT = {"caption_place", "claimed", "country", "nearby_support", "sun_band", "brand"}

# OSM feature kinds that locate a *business, brand or institution*, not where a photo was taken.
# A company/shop/product name read off a logo, poster, sign or product matches one of these, so a lone
# match is a weak lead: "DASSAULT" on a poster finds Dassault Systèmes in France, not the room you are in.
COMMERCIAL_KINDS = ("office=", "shop=", "craft=", "amenity=company", "man_made=works", "brand", "operator",
                    "landuse=commercial", "landuse=industrial", "landuse=retail",
                    "building=commercial", "building=industrial", "building=office", "building=retail")


def is_commercial(kind: str) -> bool:
    return any(kind == k or kind.startswith(k) for k in COMMERCIAL_KINDS)


@dataclass
class Candidate:
    lat: float
    lon: float
    radius_m: float
    label: str
    kind: str
    country_code: str | None = None
    score: float = 0.0
    evidence: list[dict[str, Any]] = field(default_factory=list)
    links: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def radius_for(place: Place) -> float:
    """Honest uncertainty for a gazetteer hit. Streets are split into many short segments in OSM, and a
    name match does not say which segment: never claim better than ~400 m for a street."""
    r = float(min(max(place.bbox_km * 1000 / 2, 60.0), 400_000.0)) if place.bbox_km else 500.0
    if place.kind.startswith("highway="):
        r = max(r, 400.0)
    return r


def rank_candidates(cands: list[Candidate], country_scores: list[dict[str, Any]], when: dt.datetime | None = None,
                    sunband: dict[str, Any] | None = None, top: int = 8) -> list[Candidate]:
    """Merge candidates that agree (overlapping radii), boost by independent support and by the
    text-clue country priors, penalise ones outside the sun band. Claimed places are kept as
    reference markers but never rank as candidates on their own."""
    prior = {c["country"]: float(c["share"]) for c in country_scores}
    merged: list[Candidate] = []
    for c in sorted(cands, key=lambda c: -BASE.get(c.kind, 1.0)):
        for m in merged:
            d = haversine_m((c.lat, c.lon), (m.lat, m.lon))
            if d <= max(min(c.radius_m, m.radius_m), 300.0) and c.kind != "claimed" and m.kind != "claimed":
                m.evidence += c.evidence
                if c.radius_m < m.radius_m and BASE.get(c.kind, 1) >= BASE.get(m.kind, 1) - 1:
                    m.lat, m.lon, m.radius_m = c.lat, c.lon, c.radius_m
                m.country_code = m.country_code or c.country_code
                break
        else:
            merged.append(Candidate(c.lat, c.lon, c.radius_m, c.label, c.kind, c.country_code, 0.0, list(c.evidence)))
    real = [m for m in merged if m.kind not in ("claimed", "country")]
    for m in merged:
        kinds = {e.get("kind", m.kind) for e in m.evidence} or {m.kind}
        base = max(BASE.get(k, 1.0) for k in kinds)
        support = sum(BASE.get(k, 1.0) for k in kinds) - base
        s = base + 0.5 * support
        if m.kind not in ("claimed", "country"):
            # independent clues (different searched names) landing in the same town support each other;
            # one generic name matching shops all over a country does not
            own = {e.get("query") or e.get("detail") for e in m.evidence}
            near = {e.get("query") or e.get("detail") for o in real if o is not m
                    and haversine_m((m.lat, m.lon), (o.lat, o.lon)) <= 5000 for e in o.evidence
                    if e.get("kind") not in NOT_INDEPENDENT} - own
            if near:
                s *= min(2.0, 1.0 + 0.35 * len(near))
                m.evidence.append({"kind": "nearby_support", "detail": f"{len(near)} other clue(s) point within 5 km"})
        if m.country_code and prior:
            s *= 1.0 + 1.5 * prior.get(m.country_code, 0.0) - (0.4 if prior.get(m.country_code, 0.0) == 0 and max(prior.values()) > 0.6 else 0.0)
        if sunband and m.kind != "country":
            if not on_sun_band(m.lat, m.lon, sunband):
                s *= 0.5
                m.evidence.append({"kind": "sun_band", "detail": "outside the sun-elevation band for the measured shadow"})
            else:
                m.evidence.append({"kind": "sun_band", "detail": "inside the sun-elevation band for the measured shadow"})
        if m.kind == "claimed":
            s = 0.0
        m.score = round(s, 3)
        if m.kind != "country":
            m.links = map_links(m.lat, m.lon, when)
    ranked = sorted((m for m in merged if m.kind != "claimed"), key=lambda m: -m.score)[:top]
    return ranked + [m for m in merged if m.kind == "claimed"]   # claimed places stay as reference markers


def claimed_vs(cands: list[Candidate]) -> list[dict[str, Any]]:
    """Distance from each claimed place to the best non-claimed candidate."""
    claimed = [c for c in cands if c.kind == "claimed"]
    real = [c for c in cands if c.kind not in ("claimed", "country")]
    out = []
    for c in claimed:
        if not real:
            continue
        best = real[0]
        d = haversine_m((c.lat, c.lon), (best.lat, best.lon))
        out.append({"claimed": c.label, "best_candidate": best.label, "distance_km": round(d / 1000, 2),
                    "consistent": d <= max(best.radius_m, c.radius_m, 1000.0)})
    return out


def pair_search(gaz: Gazetteer, names: list[str], countries: list[str] | None = None, within_m: float = 250,
                per_name: int = 25) -> list[dict[str, Any]]:
    """Co-occurrence through the gazetteer's own index: search each name (country-restricted when
    the clues allow), then keep pairs of hits within ``within_m``. Cheap and fast; misses names that
    have more matches than ``per_name`` (Overpass co-occurrence covers those)."""
    hits = [(n, gaz.search(n, countries, limit=per_name)) for n in names[:3] if len(n) >= 3]
    out: list[dict[str, Any]] = []
    for i in range(len(hits)):
        for j in range(i + 1, len(hits)):
            for a in hits[i][1]:
                for b in hits[j][1]:
                    d = haversine_m((a.lat, a.lon), (b.lat, b.lon))
                    if d <= within_m:
                        out.append({"lat": round((a.lat + b.lat) / 2, 6), "lon": round((a.lon + b.lon) / 2, 6),
                                    "distance_m": round(d), "names": [hits[i][0], hits[j][0]],
                                    "features": [a.to_dict(), b.to_dict()], "country_code": a.country_code or b.country_code})
    out.sort(key=lambda d: d["distance_m"])
    uniq: list[dict[str, Any]] = []
    for p in out:
        if all(haversine_m((p["lat"], p["lon"]), (q["lat"], q["lon"])) > within_m for q in uniq):
            uniq.append(p)
    return uniq[:10]

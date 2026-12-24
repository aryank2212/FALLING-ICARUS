"""Tools over free public APIs. Offline mode answers from scenario context.

Privacy: registry lookups drop owner fields (private aircraft owners are
individuals). OSM queries only ask for aviation and road infrastructure.
"""

from __future__ import annotations

import datetime as dt

import httpx

from ...geo import haversine_m
from .base import Tool, ToolContext, ToolResult, obj

PRIVATE_FIELDS = {"registered_owner", "registered_owner_country_iso_name", "registered_owner_country_name",
                  "registered_owner_operator_flag_code", "owner", "owner_name", "url_photo", "url_photo_thumbnail"}


def aircraft_registry(ctx: ToolContext, icao24: str) -> ToolResult:
    icao24 = icao24.lower().strip()
    if not (len(icao24) == 6 and all(c in "0123456789abcdef" for c in icao24)):
        raise ValueError("icao24 must be 6 hex characters")
    if ctx.offline:
        rec = ctx.world.context.get("registry", {}).get(icao24)
        return ToolResult(rec or {"found": False}, "B", "offline:scenario_registry")
    url = f"https://api.adsbdb.com/v0/aircraft/{icao24}"
    try:
        j = ctx.get_json(url)
    except httpx.HTTPStatusError as e:
        if e.response.status_code != 404:
            raise   # an outage is not evidence that the airframe is unregistered
        return ToolResult({"found": False}, "B", url)
    ac = (j.get("response") or {}).get("aircraft") or {}
    ac = {k: v for k, v in ac.items() if k not in PRIVATE_FIELDS}
    return ToolResult({"found": bool(ac), **ac}, "B", url)


def weather(ctx: ToolContext, lat: float, lon: float, t: float) -> ToolResult:
    if ctx.offline:
        return ToolResult(ctx.world.context.get("weather", {}), "B", "offline:scenario_weather")
    when = dt.datetime.fromtimestamp(t, dt.UTC)
    age_days = (dt.datetime.now(dt.UTC) - when).days
    hourly = "temperature_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m,cloud_cover,precipitation"
    if age_days <= 7:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {"latitude": lat, "longitude": lon, "hourly": hourly, "past_days": 7, "forecast_days": 1,
                  "wind_speed_unit": "ms", "timezone": "UTC"}
    else:
        url = "https://archive-api.open-meteo.com/v1/archive"
        d = when.date().isoformat()
        params = {"latitude": lat, "longitude": lon, "hourly": hourly, "start_date": d, "end_date": d,
                  "wind_speed_unit": "ms", "timezone": "UTC"}
    j = ctx.get_json(url, params)
    h = j.get("hourly", {})
    times = h.get("time", [])
    target = when.strftime("%Y-%m-%dT%H:00")
    i = times.index(target) if target in times else None
    if i is None:
        return ToolResult({"found": False, "reason": "hour not in response"}, "B", url)
    row = {k: h[k][i] for k in h if k != "time"}
    return ToolResult({"time_utc": target, **row, "temp_c": row.get("temperature_2m"),
                       "wind_speed_mps": row.get("wind_speed_10m"), "wind_from_deg": row.get("wind_direction_10m")},
                      "B", url)


OVERPASS_Q = """[out:json][timeout:20];
(
  nwr(around:{r},{lat},{lon})["aeroway"~"aerodrome|helipad|heliport|airstrip"];
  nwr(around:{r},{lat},{lon})["sport"="model_aerodrome"];
  way(around:{r_road},{lat},{lon})["highway"~"motorway|trunk|primary"];
  nwr(around:{r},{lat},{lon})["power"="plant"];
);
out center tags 60;"""


def osm_nearby(ctx: ToolContext, lat: float, lon: float, radius_m: float = 5000) -> ToolResult:
    if ctx.offline:
        feats = [dict(f, distance_m=round(haversine_m(lat, lon, f["lat"], f["lon"])))
                 for f in ctx.world.context.get("osm", [])]
        feats = [f for f in feats if f["distance_m"] <= radius_m]
        return ToolResult({"features": sorted(feats, key=lambda f: f["distance_m"])}, "C", "offline:scenario_osm")
    url = "https://overpass-api.de/api/interpreter"
    q = OVERPASS_Q.format(r=int(radius_m), r_road=int(min(radius_m, 2000)), lat=lat, lon=lon)
    j = ctx.get_json(url, data=q)
    feats = []
    for el in j.get("elements", []):
        c = el.get("center") or el
        if "lat" not in c:
            continue
        tags = el.get("tags", {})
        kind = tags.get("aeroway") or ("model_aircraft_field" if tags.get("sport") == "model_aerodrome" else None) \
            or tags.get("highway") or tags.get("power") or "feature"
        feats.append({"kind": kind, "name": tags.get("name", ""), "lat": c["lat"], "lon": c["lon"],
                      "distance_m": round(haversine_m(lat, lon, c["lat"], c["lon"]))})
    feats.sort(key=lambda f: f["distance_m"])
    return ToolResult({"features": feats[:30]}, "C", url)


def sentinel_imagery(ctx: ToolContext, lat: float, lon: float, date: str) -> ToolResult:
    """Context only. Sentinel-2 is 10 m/pixel and revisits every ~5 days: it cannot
    see aircraft or drones. It can show context (new construction, fires, a temporary
    airstrip). We hand the analyst a link rather than claim anything from pixels."""
    try:
        dt.date.fromisoformat(date)
    except ValueError:
        raise ValueError("date must be YYYY-MM-DD") from None
    url = (f"https://browser.dataspace.copernicus.eu/?zoom=14&lat={lat:.5f}&lng={lon:.5f}"
           f"&datasetId=S2_L2A_CDAS&fromTime={date}T00:00:00.000Z&toTime={date}T23:59:59.999Z")
    return ToolResult({"copernicus_browser_url": url, "resolution_m": 10,
                       "caveat": "Cannot resolve aircraft or drones. For human context review only."}, "E", url)


def tools() -> list[Tool]:
    # Read-only lookups: safe to run in parallel (requests per host are capped in ToolContext.get_json).
    lat = {"type": "number", "minimum": -90, "maximum": 90}
    lon = {"type": "number", "minimum": -180, "maximum": 180}
    return [
        Tool("aircraft_registry", "Look up an airframe by ICAO24 hex: registration, type, operator.",
             obj({"icao24": {"type": "string"}}, ["icao24"]), aircraft_registry, "B", parallel_safe=True),
        Tool("weather", "Weather at a point and unix time: wind (m/s, from-direction), temperature, gusts, cloud.",
             obj({"lat": lat, "lon": lon, "t": {"type": "number"}}, ["lat", "lon", "t"]), weather, "B", parallel_safe=True),
        Tool("osm_nearby", "Aviation and road infrastructure near a point (aerodromes, helipads, model-aircraft fields, major roads).",
             obj({"lat": lat, "lon": lon, "radius_m": {"type": "number", "minimum": 100, "maximum": 20000}}, ["lat", "lon"]),
             osm_nearby, "C", parallel_safe=True),
        Tool("sentinel_imagery", "Link to Sentinel-2 imagery for a date (context only; cannot see aircraft).",
             obj({"lat": lat, "lon": lon, "date": {"type": "string"}}, ["lat", "lon", "date"]), sentinel_imagery, "E", parallel_safe=True),
    ]

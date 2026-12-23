"""ADS-B ingest: poll a free public aggregator, normalise, store, rebuild tracks.

Providers (no key required for the first two):
  adsb.lol        https://api.adsb.lol/v2/point/{lat}/{lon}/{radius_nm}
  airplanes.live  https://api.airplanes.live/v2/point/{lat}/{lon}/{radius_nm}
  opensky         https://opensky-network.org/api/states/all?lamin=..   (optional OAuth2 client credentials)

Be a good citizen: poll no faster than every 5 s, and respect each provider's terms.
Aircraft only: we store transponder broadcasts, never anything about people.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx

from ..models import Track, TrackPoint

FT, KT = 0.3048, 0.514444
MIN_INTERVAL_S = 5.0


def normalise_readsb(j: dict[str, Any]) -> list[dict[str, Any]]:
    """adsb.lol / airplanes.live (readsb JSON) -> normalised position rows."""
    now = j.get("now", time.time() * 1000) / 1000.0
    rows = []
    for a in j.get("ac", []) or []:
        if "lat" not in a or "lon" not in a:
            continue
        alt = a.get("alt_geom", a.get("alt_baro"))
        if alt == "ground":
            alt = 0
        rows.append({
            "icao24": str(a.get("hex", "")).lower().lstrip("~"), "t": round(now - float(a.get("seen_pos", 0) or 0), 2),
            "lat": a["lat"], "lon": a["lon"], "alt_m": round(float(alt or 0) * FT, 1),
            "gs_mps": round(float(a["gs"]) * KT, 2) if a.get("gs") is not None else None,
            "track_deg": a.get("track"), "callsign": (a.get("flight") or "").strip(),
            "category": a.get("category") or "", "nic": a.get("nic"), "nacp": a.get("nac_p"),
        })
    return rows


def normalise_opensky(j: dict[str, Any]) -> list[dict[str, Any]]:
    cats = {2: "A1", 3: "A2", 4: "A3", 5: "A4", 6: "A5", 7: "A6", 8: "A7", 14: "B6"}
    rows = []
    for s in j.get("states") or []:
        if s[5] is None or s[6] is None:
            continue
        alt = s[13] if s[13] is not None else s[7]
        rows.append({"icao24": s[0].lower(), "t": float(s[3] or s[4]), "lat": s[6], "lon": s[5],
                     "alt_m": float(alt or 0), "gs_mps": s[9], "track_deg": s[10], "callsign": (s[1] or "").strip(),
                     "category": cats.get(s[17], "") if len(s) > 17 else "", "nic": None, "nacp": None})
    return rows


class AdsbPoller:
    def __init__(self, lat: float, lon: float, radius_km: float = 40.0, provider: str | None = None):
        self.lat, self.lon, self.radius_km = lat, lon, radius_km
        self.provider = provider or os.environ.get("ADSB_PROVIDER", "adsb.lol")
        self.client = httpx.Client(timeout=15.0, headers={"User-Agent": "skywatch/0.1 (passive airspace research)"})
        self._token: tuple[str, float] | None = None
        self._last = 0.0

    def _opensky_headers(self) -> dict[str, str]:
        cid, sec = os.environ.get("OPENSKY_CLIENT_ID"), os.environ.get("OPENSKY_CLIENT_SECRET")
        if not (cid and sec):
            return {}
        if not self._token or self._token[1] < time.time() + 30:
            r = self.client.post("https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token",
                                 data={"grant_type": "client_credentials", "client_id": cid, "client_secret": sec})
            r.raise_for_status()
            j = r.json()
            self._token = (j["access_token"], time.time() + j.get("expires_in", 1800))
        return {"Authorization": f"Bearer {self._token[0]}"}

    def poll(self) -> list[dict[str, Any]]:
        wait = MIN_INTERVAL_S - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        nm = max(1, round(self.radius_km / 1.852))
        if self.provider in ("adsb.lol", "airplanes.live"):
            host = "api.adsb.lol" if self.provider == "adsb.lol" else "api.airplanes.live"
            r = self.client.get(f"https://{host}/v2/point/{self.lat:.4f}/{self.lon:.4f}/{nm}")
            r.raise_for_status()
            rows = normalise_readsb(r.json())
        elif self.provider == "opensky":
            d = self.radius_km / 111.0
            r = self.client.get("https://opensky-network.org/api/states/all", headers=self._opensky_headers(),
                                params={"lamin": self.lat - d, "lamax": self.lat + d, "lomin": self.lon - d * 1.6,
                                        "lomax": self.lon + d * 1.6, "extended": 1})
            r.raise_for_status()
            rows = normalise_opensky(r.json())
        else:
            raise ValueError(f"unknown provider {self.provider}")
        for row in rows:
            row["source"] = self.provider
        return rows


class AdsbStore:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS positions (icao24 TEXT, t REAL, lat REAL, lon REAL, alt_m REAL,
            gs_mps REAL, track_deg REAL, callsign TEXT, category TEXT, nic INTEGER, nacp INTEGER, source TEXT,
            PRIMARY KEY (icao24, t))""")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_t ON positions(t)")

    def add(self, rows: Iterable[dict[str, Any]]) -> int:
        cols = ("icao24", "t", "lat", "lon", "alt_m", "gs_mps", "track_deg", "callsign", "category", "nic", "nacp", "source")
        # only "?" placeholders are interpolated; values are always bound parameters
        cur = self.db.executemany(f"INSERT OR IGNORE INTO positions VALUES ({','.join('?' * len(cols))})",  # noqa: S608
                                  [tuple(r.get(c) for c in cols) for r in rows])
        self.db.commit()
        return cur.rowcount

    def tracks(self, t0: float = 0, t1: float = 1e12) -> list[Track]:
        out: dict[str, Track] = {}
        for row in self.db.execute("SELECT icao24,t,lat,lon,alt_m,gs_mps,track_deg,callsign,category,nic,nacp "
                                   "FROM positions WHERE t BETWEEN ? AND ? ORDER BY icao24, t", (t0, t1)):
            icao, t, la, lo, alt, gs, trk, cs, cat, nic, nacp = row
            tr = out.setdefault(icao, Track(icao, cs or "", cat or ""))
            tr.callsign = tr.callsign or cs or ""
            tr.category = tr.category or cat or ""
            tr.points.append(TrackPoint(t, la, lo, alt, gs, trk, nic, nacp))
        return list(out.values())

    def rows(self, t0: float, t1: float) -> list[dict[str, Any]]:
        cols = ("icao24", "t", "lat", "lon", "alt_m", "gs_mps", "track_deg", "callsign", "category", "nic", "nacp")
        return [dict(zip(cols, r)) for r in self.db.execute(
            "SELECT icao24,t,lat,lon,alt_m,gs_mps,track_deg,callsign,category,nic,nacp FROM positions "
            "WHERE t BETWEEN ? AND ? ORDER BY t", (t0, t1)).fetchall()]

    def prune(self, before: float, keep: Iterable[tuple[float, float]] = ()) -> int:
        """Delete positions older than ``before``, except inside the ``keep`` time windows."""
        n, t = 0, 0.0
        for a, b in sorted(keep):
            if a >= before:
                break
            if a > t:
                n += self.db.execute("DELETE FROM positions WHERE t >= ? AND t < ?", (t, a)).rowcount
            t = max(t, b)
        n += self.db.execute("DELETE FROM positions WHERE t >= ? AND t < ?", (t, before)).rowcount
        self.db.commit()
        return n


def record(lat: float, lon: float, radius_km: float, minutes: float, out_jsonl: str | Path,
           provider: str | None = None, verbose: bool = True) -> int:
    """Record ADS-B to JSONL (the ground-truth log for real-data evaluation)."""
    poller = AdsbPoller(lat, lon, radius_km, provider)
    end = time.time() + minutes * 60
    n = 0
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "a") as f:
        while time.time() < end:
            try:
                rows = poller.poll()
            except httpx.HTTPError as e:
                if verbose:
                    print(f"poll error: {e}; backing off 30 s")
                time.sleep(30)
                continue
            for r in rows:
                f.write(json.dumps(r) + "\n")
            n += len(rows)
            if verbose:
                print(f"{time.strftime('%H:%M:%S')} {len(rows)} aircraft, {n} rows total")
    return n


def load_jsonl(path: str | Path) -> list[Track]:
    store = AdsbStore()
    with open(path) as f:
        store.add(json.loads(line) for line in f if line.strip())
    return store.tracks()

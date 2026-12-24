"""Synthetic scenario generator (bold extension #4, feature-level digital twin).

Generates ADS-B tracks, non-cooperative sources (drones, transponder-off
helicopters), non-aircraft noise (birds, wind, road), and the acoustic events
each station would report, with ground truth on every event.

Deliberate realism, so the benchmark is not self-fulfilling:
* the generator's audibility and timing models differ from the matcher's defaults
* node clocks have unknown offsets (to exercise self-calibration)
* class confusion grows with range, and some noise events sound like aircraft
* some ADS-B aircraft have no emitter category; one track is spoofed;
  a cluster of aircraft reports degraded GNSS integrity (jamming zone)

All names, registrations and places are fictional and marked SYNTHETIC.
This simulates features (class probabilities, peak times), not raw audio.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..fusion.doppler import predicted_ratio
from ..fusion.sound_delay import effective_c
from ..geo import bearing_deg, destination, haversine_m
from ..models import ALL_CLASSES, AcousticEvent, Station, Track, TrackPoint

CLASS_PROFILE = {
    #           category, speed m/s range, altitude m range, CPA radius km
    "jet":        (["A3", "A3", "A5", "A4"], (110, 240), (900, 11000), 18.0),
    "prop":       (["A1", "A2"], (45, 110), (300, 3000), 8.0),
    "helicopter": (["A7"], (35, 70), (150, 900), 8.0),
}
# generator's "true" audibility, intentionally not identical to FusionParams defaults
TRUE_R50 = {"jet": 13_000.0, "prop": 5_500.0, "helicopter": 7_500.0, "drone": 350.0}
TRUE_SCALE = {"jet": 3_000.0, "prop": 1_500.0, "helicopter": 1_800.0, "drone": 100.0}


@dataclass
class Scenario:
    seed: int
    t0: float
    duration_s: float
    stations: list[Station]
    tracks: list[Track]
    events: list[AcousticEvent]
    hidden_tracks: list[Track] = field(default_factory=list)  # ground truth only, not ADS-B
    context: dict[str, Any] = field(default_factory=dict)
    true_clock_offsets: dict[str, float] = field(default_factory=dict)
    # ground truth only: where spoofed ADS-B points really were, {icao24: [[t, lat, lon], ...]}
    true_positions: dict[str, list[list[float]]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed, "t0": self.t0, "duration_s": self.duration_s,
            "stations": [s.to_dict() for s in self.stations],
            "tracks": [t.to_dict() for t in self.tracks],
            "events": [e.to_dict() for e in self.events],
            "hidden_tracks": [t.to_dict() for t in self.hidden_tracks],
            "context": self.context, "true_clock_offsets": self.true_clock_offsets,
            "true_positions": self.true_positions,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Scenario":
        return cls(d["seed"], d["t0"], d["duration_s"], [Station(**s) for s in d["stations"]],
                   [Track.from_dict(t) for t in d["tracks"]], [AcousticEvent.from_dict(e) for e in d["events"]],
                   [Track.from_dict(t) for t in d.get("hidden_tracks", [])], d.get("context", {}),
                   d.get("true_clock_offsets", {}), d.get("true_positions", {}))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> "Scenario":
        return cls.from_dict(json.loads(Path(path).read_text()))


def _line_track(rng: random.Random, icao: str, callsign: str, category: str, lat0: float, lon0: float,
                cpa_km: float, speed: float, alt: float, t_mid: float, half_span: float = 450.0,
                step: float = 5.0) -> Track:
    heading = rng.uniform(0, 360)
    off_brg = rng.uniform(0, 360)
    clat, clon = destination(lat0, lon0, off_brg, cpa_km * 1000 * math.sqrt(rng.random()))
    pts = []
    t = t_mid - half_span
    while t <= t_mid + half_span:
        d = (t - t_mid) * speed
        la, lo = destination(clat, clon, heading if d >= 0 else (heading + 180) % 360, abs(d))
        pts.append(TrackPoint(round(t, 1), la, lo, alt, speed, heading, nic=8, nacp=9))
        t += step
    return Track(icao, callsign, category, pts)


def _cpa(track: Track, st: Station, c: float = 340.0) -> tuple[float, float]:
    best_t, best_r = track.t_start, float("inf")
    for p in track.points:
        h = haversine_m(st.lat, st.lon, p.lat, p.lon)
        r = math.hypot(h, p.alt_m - st.alt_m)
        if r < best_r:
            best_t, best_r = p.t, r
    return best_t, best_r


def _class_probs(rng: random.Random, true_cls: str, accuracy: float, confusers: dict[str, float] | None = None) -> dict[str, float]:
    others = [c for c in ALL_CLASSES if c != true_cls]
    w = [rng.gammavariate(0.5, 1.0) * (confusers or {}).get(c, 0.5) for c in others]
    s = sum(w) or 1.0
    probs = {true_cls: accuracy}
    for c, wi in zip(others, w):
        probs[c] = (1 - accuracy) * wi / s
    return {k: round(v, 4) for k, v in probs.items()}


def generate(seed: int = 7, n_adsb: int = 45, n_drones: int = 6, n_dark_heli: int = 2,
             n_noise: int = 40, duration_s: float = 3600.0, lat0: float = 52.05, lon0: float = 5.15,
             t0: float = 1_765_000_000.0) -> Scenario:
    rng = random.Random(seed)
    # weather comes from its own RNG stream so it does not reshuffle the rest of the scenario
    wrng = random.Random(seed * 7919 + 1)
    drng = random.Random(seed * 31 + 7)   # Doppler measurements, also a separate stream
    TRUE_WEATHER = {"temp_c": round(wrng.uniform(2.0, 24.0), 1), "wind_speed_mps": round(wrng.uniform(1.0, 12.0), 1),
                    "wind_from_deg": round(wrng.uniform(0, 360)), }
    stations = [
        Station("node-A", lat0, lon0, 5.0, has_bearing=True),
        Station("node-B", *destination(lat0, lon0, 90, 6000), 3.0),
        Station("node-C", *destination(lat0, lon0, 35, 5000), 8.0),
    ]
    true_offsets = {"node-A": 0.0, "node-B": round(rng.uniform(2.0, 4.0), 2), "node-C": round(rng.uniform(-2.0, -0.5), 2)}
    c_true = 331.3 * math.sqrt(1 + TRUE_WEATHER["temp_c"] / 273.15)  # truth uses 12 C; matcher default assumes 15 C

    tracks: list[Track] = []
    registry: dict[str, dict[str, str]] = {}
    for _ in range(n_adsb):
        cls = rng.choices(["jet", "prop", "helicopter"], weights=[0.6, 0.25, 0.15])[0]
        cats, spd, alt, cpa_km = CLASS_PROFILE[cls]
        icao = f"{rng.randrange(0x400000, 0x4FFFFF):06x}"
        cat = rng.choice(cats) if rng.random() > 0.12 else ""  # ~12% broadcast no category
        cs = f"SYN{rng.randrange(100, 999)}"
        tr = _line_track(rng, icao, cs, cat, lat0, lon0, cpa_km, rng.uniform(*spd), rng.uniform(*alt),
                         t0 + rng.uniform(300, duration_s - 300))
        tr.category_truth = cls  # type: ignore[attr-defined]
        tracks.append(tr)
        registry[icao] = {"registration": f"SW-{icao[-3:].upper()}", "type": {"jet": "A320 (SYNTHETIC)", "prop": "C172/ATR72 (SYNTHETIC)", "helicopter": "EC135 (SYNTHETIC)"}[cls],
                          "operator": "Synthetic Air", "source": "synthetic registry"}

    # spoofed track: position jumps 25 km mid-track (GNSS spoofing signature)
    sp = tracks[0]
    mid = len(sp.points) // 2
    true_positions = {sp.icao24: [[p.t, p.lat, p.lon] for p in sp.points[mid:mid + 12]]}
    for p in sp.points[mid:mid + 12]:
        p.lat, p.lon = destination(p.lat, p.lon, 45, 25_000)
    # jamming zone: 4 far-away aircraft with degraded integrity in one cell (no acoustic effect)
    jlat, jlon = destination(lat0, lon0, 20, 60_000)
    for k in range(4):
        icao = f"{rng.randrange(0x500000, 0x5FFFFF):06x}"
        tr = _line_track(rng, icao, f"SYJ{k}", "A3", jlat, jlon, 3.0, 200, 9000, t0 + 1800, 200)
        for p in tr.points:
            p.nic, p.nacp = 0, 2
        tracks.append(tr)

    hidden: list[Track] = []
    for i in range(n_drones):
        st = rng.choice(stations)
        tr = _line_track(rng, f"drone{i}", "", "B6", st.lat, st.lon, 0.3, rng.uniform(6, 15), rng.uniform(30, 110),
                         t0 + rng.uniform(200, duration_s - 200), half_span=120, step=2)
        tr.category_truth = "drone"  # type: ignore[attr-defined]
        hidden.append(tr)
    for i in range(n_dark_heli):
        tr = _line_track(rng, f"dark{i}", "", "A7", lat0, lon0, 3.0, rng.uniform(40, 60), rng.uniform(150, 400),
                         t0 + rng.uniform(400, duration_s - 400))
        tr.category_truth = "helicopter"  # type: ignore[attr-defined]
        hidden.append(tr)

    events: list[AcousticEvent] = []
    counter = {s.node_id: 0 for s in stations}

    def new_id(node: str) -> str:
        counter[node] += 1
        return f"{node}-{counter[node]:04d}"

    def emit(tr: Track, cls: str, truth: str) -> None:
        for st in stations:
            t_cpa, r = _cpa(tr, st)
            z = max(min((r - TRUE_R50[cls]) / TRUE_SCALE[cls], 50), -50)
            if rng.random() > 1 / (1 + math.exp(z)):
                continue
            # sound travels with the scenario's stated surface wind (truth; the matcher only
            # knows about it when it is given the weather, see FusionParams.with_weather)
            src = tr.position_at(t_cpa)
            c_path = c_true if src is None else effective_c(TRUE_WEATHER["temp_c"], TRUE_WEATHER["wind_speed_mps"],
                                                             TRUE_WEATHER["wind_from_deg"], bearing_deg(st.lat, st.lon, src[0], src[1]))
            t_heard = t_cpa + r / c_path
            sig = 2.0 + 1.2 * r / 1000
            t_obs = t_heard + true_offsets[st.node_id] + rng.gauss(0, sig) + rng.gauss(0, 0.5)
            closeness = 1 / (1 + math.exp((r - 0.6 * TRUE_R50[cls]) / TRUE_SCALE[cls]))
            # Real AudioSet-style classifiers confuse distant jets/props/helicopters a lot;
            # accuracy here falls from ~0.8 overhead to ~0.2 at the edge of audibility,
            # and confusion mass goes mostly to the other aircraft classes.
            acc = 0.2 + 0.6 * closeness + rng.uniform(-0.12, 0.12)
            confusers: dict[str, dict[str, float]] = {
                "jet": {"prop": 5, "helicopter": 2, "wind": 2}, "prop": {"jet": 4, "helicopter": 3, "drone": 1.5, "road": 2},
                "helicopter": {"prop": 4, "jet": 2, "road": 1.5}, "drone": {"prop": 3, "bird": 2, "helicopter": 1}}
            probs = _class_probs(rng, cls, max(0.12, min(acc, 0.92)), confusers[cls])
            snr = round(max(3.0, 35 - 20 * math.log10(max(r, 50) / 100)), 1)
            brg = None
            if st.has_bearing:
                pos = tr.position_at(t_heard - r / c_path)
                if pos:
                    brg = round((bearing_deg(st.lat, st.lon, pos[0], pos[1]) + rng.gauss(0, 8)) % 360, 1)
            ev = AcousticEvent(new_id(st.node_id), st.node_id, round(t_obs, 2), probs, snr,
                               round(rng.uniform(8, 40), 1), brg, 15.0, None, truth)
            # Doppler ratio: measurable when there is a clear tone, more often at high SNR (own RNG stream)
            if drng.random() < (0.8 if snr >= 15 else 0.4 if snr >= 8 else 0.0):
                r_true = predicted_ratio(tr, st, t_cpa, c_path)
                if r_true:
                    ev.doppler_ratio = round(r_true * math.exp(drng.gauss(0, 0.015)), 4)
                    ev.doppler_sigma = 0.02
            events.append(ev)

    for tr in tracks:
        truth_cls = getattr(tr, "category_truth", None)
        if truth_cls:
            emit(tr, truth_cls, f"adsb:{tr.icao24}:{truth_cls}")
    for tr in hidden:
        cls = tr.category_truth  # type: ignore[attr-defined]
        emit(tr, cls, f"unknown:{cls}:{tr.icao24}")

    noise_conf: dict[str, dict[str, float]] = {"bird": {"drone": 4, "prop": 1.5}, "wind": {"jet": 4, "prop": 1.5}, "road": {"prop": 3, "helicopter": 2, "jet": 2}}
    for _ in range(n_noise):
        st = rng.choice(stations)
        kind = rng.choice(["bird", "wind", "road"])
        hard = rng.random() < 0.2  # sounds a lot like an aircraft
        acc = rng.uniform(0.15, 0.35) if hard else rng.uniform(0.5, 0.9)
        probs = _class_probs(rng, kind, acc, noise_conf[kind])
        brg = round(rng.uniform(0, 360), 1) if st.has_bearing else None
        events.append(AcousticEvent(new_id(st.node_id), st.node_id, round(t0 + rng.uniform(0, duration_s), 2),
                                    probs, round(rng.uniform(4, 20), 1), round(rng.uniform(2, 30), 1), brg, 25.0, None,
                                    f"noise:{kind}"))
        if kind == "road" and drng.random() < 0.5:
            # a passing car or truck: 12-33 m/s a few tens of metres away
            v, d = drng.uniform(12, 33), drng.uniform(15, 80)
            rr = v * v * 8.0 / math.hypot(d, v * 8.0)
            events[-1].doppler_ratio = round((340 + rr) / (340 - rr) * math.exp(drng.gauss(0, 0.015)), 4)
        elif kind == "bird" and drng.random() < 0.15:
            events[-1].doppler_ratio = round(math.exp(abs(drng.gauss(0, 0.05))), 4)   # birdsong pitch varies anyway
    events.sort(key=lambda e: e.t_obs)
    for tr in tracks + hidden:
        if hasattr(tr, "category_truth"):
            delattr(tr, "category_truth")

    field_lat, field_lon = destination(lat0, lon0, 200, 4000)
    context = {
        "synthetic": True,
        "weather": {**TRUE_WEATHER, "cloud_base_m": 1200, "source": "synthetic weather"},
        "osm": [
            {"kind": "aerodrome", "name": "Synthetic Field (SYNTHETIC)", "lat": field_lat, "lon": field_lon},
            {"kind": "helipad", "name": "Synthetic Hospital Helipad (SYNTHETIC)", "lat": destination(lat0, lon0, 300, 2500)[0], "lon": destination(lat0, lon0, 300, 2500)[1]},
            {"kind": "motorway", "name": "A-Synthetic", "lat": destination(lat0, lon0, 160, 900)[0], "lon": destination(lat0, lon0, 160, 900)[1]},
            {"kind": "model_aircraft_field", "name": "Synthetic RC Club (SYNTHETIC)", "lat": destination(lat0, lon0, 80, 3000)[0], "lon": destination(lat0, lon0, 80, 3000)[1]},
        ],
        "registry": registry,
    }
    return Scenario(seed, t0, duration_s, stations, tracks, events, hidden, context, true_offsets, true_positions)

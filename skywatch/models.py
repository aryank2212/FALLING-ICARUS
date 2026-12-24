"""Core data types shared by every layer."""

from __future__ import annotations

import bisect
from dataclasses import asdict, dataclass, field
from operator import attrgetter
from typing import Any

from .geo import bearing_deg, haversine_m

_BY_TIME = attrgetter("t")

# Acoustic classes the audio layer reports. Aircraft classes first.
AIRCRAFT_CLASSES = ("jet", "prop", "helicopter", "drone")
NOISE_CLASSES = ("bird", "wind", "road")
ALL_CLASSES = AIRCRAFT_CLASSES + NOISE_CLASSES

# ADS-B emitter category -> expected acoustic class.
# A1 light (<7t, mostly piston), A2 small (turboprops/bizjets), A3-A6 large/heavy,
# A7 rotorcraft, B6 UAV. Unknown categories map to None (no class prior).
CATEGORY_TO_CLASS = {
    "A1": "prop", "A2": "prop", "A3": "jet", "A4": "jet", "A5": "jet", "A6": "jet",
    "A7": "helicopter", "B6": "drone",
}


@dataclass
class Station:
    node_id: str
    lat: float
    lon: float
    alt_m: float = 0.0
    has_bearing: bool = False  # True for nodes with a mic array / TDOA-derived bearing
    clock_offset_s: float = 0.0  # estimated by self-calibration, subtracted from timestamps
    noise_floor_db: float = 40.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrackPoint:
    t: float
    lat: float
    lon: float
    alt_m: float
    gs_mps: float | None = None
    track_deg: float | None = None
    nic: int | None = None  # navigation integrity category (GNSS quality), 0 = unknown/bad
    nacp: int | None = None


@dataclass
class Track:
    icao24: str
    callsign: str = ""
    category: str = ""
    points: list[TrackPoint] = field(default_factory=list)

    def sort(self) -> None:
        self.points.sort(key=lambda p: p.t)

    @property
    def t_start(self) -> float:
        return self.points[0].t

    @property
    def t_end(self) -> float:
        return self.points[-1].t

    @property
    def expected_class(self) -> str | None:
        return CATEGORY_TO_CLASS.get(self.category)

    def position_at(self, t: float, max_extrapolate_s: float = 30.0) -> tuple[float, float, float] | None:
        """Linear interpolation (lat, lon, alt). Short extrapolation at the ends."""
        pts = self.points
        if not pts:
            return None
        if t < pts[0].t - max_extrapolate_s or t > pts[-1].t + max_extrapolate_s:
            return None
        if len(pts) == 1:
            p = pts[0]
            return p.lat, p.lon, p.alt_m
        i = bisect.bisect_left(pts, t, key=_BY_TIME)  # O(log n): called hundreds of times per candidate
        i = min(max(i, 1), len(pts) - 1)
        a, b = pts[i - 1], pts[i]
        span = b.t - a.t
        f = 0.0 if span <= 0 else (t - a.t) / span
        return (a.lat + f * (b.lat - a.lat), a.lon + f * (b.lon - a.lon), a.alt_m + f * (b.alt_m - a.alt_m))

    def slant_range_m(self, t: float, st: Station) -> float | None:
        pos = self.position_at(t)
        if pos is None:
            return None
        lat, lon, alt = pos
        h = haversine_m(st.lat, st.lon, lat, lon)
        return (h * h + (alt - st.alt_m) ** 2) ** 0.5

    def bearing_from(self, t: float, st: Station) -> float | None:
        pos = self.position_at(t)
        if pos is None:
            return None
        return bearing_deg(st.lat, st.lon, pos[0], pos[1])

    def to_dict(self, max_points: int | None = None) -> dict[str, Any]:
        pts = self.points
        if max_points and len(pts) > max_points:
            step = max(1, len(pts) // max_points)
            pts = pts[::step] + [pts[-1]]
        return {"icao24": self.icao24, "callsign": self.callsign, "category": self.category,
                "points": [asdict(p) for p in pts]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Track":
        t = cls(d["icao24"], d.get("callsign", ""), d.get("category", ""),
                [TrackPoint(**p) for p in d.get("points", [])])
        t.sort()
        return t


@dataclass
class AcousticEvent:
    """A loudness peak detected by a node. t_obs is node-local time of the peak."""
    event_id: str
    node_id: str
    t_obs: float
    class_probs: dict[str, float]
    snr_db: float = 10.0
    duration_s: float = 10.0
    bearing_deg: float | None = None
    bearing_sigma_deg: float = 15.0
    image_crop_b64: str | None = None
    truth: str | None = None  # ground-truth label, only set in sim/eval data
    doppler_ratio: float | None = None  # f_before / f_after around the peak (fusion/doppler.py), if measured
    doppler_sigma: float = 0.02         # relative uncertainty of that ratio
    t_onset: float | None = None        # precise onset of a sharp feature (PPS-timed nodes), for TDOA (#11)
    onset_sigma_s: float = 0.005
    # what a camera at the node saw (perception/vision_link.py): boxes and calibration, never pixels
    camera: dict[str, Any] | None = None

    @property
    def top_class(self) -> str:
        return max(self.class_probs, key=self.class_probs.__getitem__)

    @property
    def p_aircraft(self) -> float:
        return sum(self.class_probs.get(c, 0.0) for c in AIRCRAFT_CLASSES)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("image_crop_b64", None)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AcousticEvent":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in keys})

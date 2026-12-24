"""Camera evidence: does what the camera saw fit the aircraft we think we heard? (#24)

Light arrives at once, sound does not. A jet 5 km away is heard 15 s late and has moved 3 km by then, so a
photo is compared with where each aircraft was **when the photo was taken**, never with where it was when it
made the sound.

``check`` compares one box with one aircraft, for the report. ``apply_camera`` turns a frame into evidence
for matching. Every candidate gets a log-likelihood ratio against "the source is something without ADS-B":

* a box where the aircraft should be, about as large as it should look, supports it;
* an aircraft that should have been plainly visible and was not found counts against it, but only mildly,
  because cloud and haze hide aircraft (``CLEAR_SKY``), and not at all in the dark;
* a box explained by another known aircraft is no evidence for an unknown one;
* an aircraft out of view, or too small to be found, is neither supported nor contradicted.

The ratio is limited to +-``MAX_LL``, so a camera that was knocked askew cannot overrule sound and ADS-B.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from ..geo import angle_diff_deg, haversine_m
from ..models import Station, Track

# Typical wingspans (m) per acoustic class; coarse but adequate for a 3x sanity check.
TYPICAL_SPAN_M = {"jet": 35.0, "prop": 12.0, "helicopter": 11.0, "drone": 0.5}
# The ADS-B emitter category says more about size than the class does.
SPAN_BY_CATEGORY_M = {"A1": 11.0, "A2": 18.0, "A3": 34.0, "A4": 38.0, "A5": 62.0, "A7": 12.0, "B6": 0.5}

# Chance that the detector finds an aircraft this many pixels wide (measured, see docs/vision-evaluation.md).
DETECT_W50_PX, DETECT_SLOPE, DETECT_MAX = 8.0, 5.0, 0.95
CLEAR_SKY = 0.5              # chance that nothing hides an aircraft that is in view
FALSE_BOXES = {"aircraft": 0.05, "bird": 0.3, "unknown_airborne": 0.1}   # unrelated boxes per frame
LABEL_GIVEN_AIRCRAFT = {"aircraft": 1.0, "bird": 0.15, "unknown_airborne": 0.05}
UNKNOWN_SEEN = 0.1           # chance that a source without ADS-B is itself in view and found
SIZE_SIGMA_LN = 0.6          # wingspans vary and aircraft are seen at an angle
SIZE_RANGE_LN = 4.0          # unrelated boxes: any size from about 5 to 300 px
MAX_LL = 3.0
MAX_RANGE_M = 30_000.0


@dataclass
class CameraModel:
    """A fixed camera. Without ``elevation_deg`` only left-right position is used."""
    heading_deg: float      # azimuth of the optical axis
    hfov_deg: float         # horizontal field of view
    width_px: int
    elevation_deg: float | None = None   # of the optical axis, above the horizon
    roll_deg: float = 0.0                # clockwise rotation of the camera seen from behind it
    sigma_deg: float = 5.0               # how far off the pointing may be

    @property
    def focal_px(self) -> float:
        return self.width_px / 2 / math.tan(math.radians(self.hfov_deg) / 2)

    def scaled(self, width_px: int) -> "CameraModel":
        """The same camera for a resized (not cropped) frame."""
        return CameraModel(self.heading_deg, self.hfov_deg, width_px, self.elevation_deg, self.roll_deg, self.sigma_deg)

    def project(self, azimuth_deg: float, elevation_deg: float) -> tuple[float, float] | None:
        """Pixel offset (right, down) from the frame centre, or None behind the camera."""
        da = math.radians(angle_diff_deg(azimuth_deg, self.heading_deg))
        f = self.focal_px
        if self.elevation_deg is None:
            return (f * math.tan(da), 0.0) if abs(da) < math.radians(85) else None
        e, e0, r = math.radians(elevation_deg), math.radians(self.elevation_deg), math.radians(self.roll_deg)
        right = math.cos(e) * math.sin(da)
        ahead = math.cos(e) * math.cos(da)
        up = math.sin(e)
        depth = ahead * math.cos(e0) + up * math.sin(e0)
        if depth < 0.05:
            return None
        x, y = f * right / depth, -f * (up * math.cos(e0) - ahead * math.sin(e0)) / depth
        return x * math.cos(r) + y * math.sin(r), -x * math.sin(r) + y * math.cos(r)

    def direction(self, x: float, y: float) -> tuple[float, float | None]:
        """(azimuth, elevation) of a pixel offset from the frame centre. The inverse of ``project``."""
        f = self.focal_px
        if self.elevation_deg is None:
            return (self.heading_deg + math.degrees(math.atan2(x, f))) % 360, None
        e0, r = math.radians(self.elevation_deg), math.radians(self.roll_deg)
        x, y = x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)
        ahead, up = f * math.cos(e0) + y * math.sin(e0), f * math.sin(e0) - y * math.cos(e0)
        return (self.heading_deg + math.degrees(math.atan2(x, ahead))) % 360, math.degrees(math.atan2(up, math.hypot(x, ahead)))


@dataclass
class CrossModalCheck:
    expected_width_px: float
    observed_width_px: float
    size_ratio: float
    expected_azimuth_deg: float
    observed_azimuth_deg: float
    azimuth_error_deg: float
    consistent: bool
    reasons: list[str]
    expected_elevation_deg: float | None = None
    observed_elevation_deg: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check(bbox_x0: float, bbox_x1: float, cam: CameraModel, adsb_range_m: float,
          adsb_bearing_deg: float, cls: str, size_tolerance: float = 3.0,
          azimuth_tolerance_deg: float = 10.0, span_m: float | None = None, y_offset: float = 0.0,
          adsb_elevation_deg: float | None = None) -> CrossModalCheck:
    """``y_offset`` is the box centre below the middle of the frame, in pixels."""
    span = span_m or TYPICAL_SPAN_M.get(cls, 20.0)
    exp_w = cam.focal_px * span / max(adsb_range_m, 1.0)
    obs_w = max(bbox_x1 - bbox_x0, 1.0)
    ratio = obs_w / max(exp_w, 1e-6)
    obs_az, obs_el = cam.direction((bbox_x0 + bbox_x1) / 2 - cam.width_px / 2, y_offset)
    az_err = angle_diff_deg(obs_az, adsb_bearing_deg)
    tolerance = max(azimuth_tolerance_deg, 2 * cam.sigma_deg)
    reasons = []
    if not (1 / size_tolerance <= ratio <= size_tolerance):
        reasons.append(f"apparent size {obs_w:.0f}px vs expected {exp_w:.1f}px (x{ratio:.1f})")
    # degrees of azimuth shrink towards the zenith; compare angles on the sky
    if abs(az_err) * math.cos(math.radians(adsb_elevation_deg or 0.0)) > tolerance:
        reasons.append(f"azimuth off by {az_err:.1f} deg")
    if obs_el is not None and adsb_elevation_deg is not None and abs(obs_el - adsb_elevation_deg) > tolerance:
        reasons.append(f"elevation off by {obs_el - adsb_elevation_deg:.1f} deg")
    return CrossModalCheck(round(exp_w, 2), obs_w, round(ratio, 2), round(adsb_bearing_deg, 1),
                           round(obs_az, 1), round(az_err, 1), not reasons, reasons,
                           round(adsb_elevation_deg, 1) if adsb_elevation_deg is not None else None,
                           round(obs_el, 1) if obs_el is not None else None)


def span_m(tr: Track) -> float:
    return SPAN_BY_CATEGORY_M.get(tr.category) or TYPICAL_SPAN_M.get(tr.expected_class or "", 25.0)


def sky_position(tr: Track, st: Station, t: float) -> tuple[float, float, float] | None:
    """(azimuth, elevation, slant range) of an aircraft as seen from the station at ``t``."""
    pos, brg, rng = tr.position_at(t), tr.bearing_from(t, st), tr.slant_range_m(t, st)
    if pos is None or brg is None or rng is None:
        return None
    return brg, math.degrees(math.atan2(pos[2] - st.alt_m, max(haversine_m(st.lat, st.lon, pos[0], pos[1]), 1.0))), rng


def _phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _pdf(x: float, sigma: float) -> float:
    return math.exp(-0.5 * (x / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def p_detect(width_px: float) -> float:
    return DETECT_MAX / (1 + (DETECT_W50_PX / max(width_px, 1e-3)) ** DETECT_SLOPE)


@dataclass
class _View:
    """Where one aircraft should be in the frame."""
    p_found: float
    density: list[float]   # per box: how much better this aircraft explains it than chance does
    dark: bool

    def likelihood(self, background: list[float]) -> float:
        miss = 1.0 if self.dark else 1 - self.p_found
        return miss + self.p_found * sum(d / b for d, b in zip(self.density, background))


def _view(tr: Track, st: Station, t: float, cam: CameraModel, h: float, boxes: list[dict[str, Any]], dark: bool) -> _View | None:
    sky = sky_position(tr, st, t)
    if sky is None or sky[1] < 0 or sky[2] > MAX_RANGE_M:
        return None
    at = cam.project(sky[0], sky[1])
    if at is None:
        return None
    w, f = float(cam.width_px), cam.focal_px
    speed = next((p.gs_mps for p in reversed(tr.points) if p.gs_mps), 150.0)
    lag_deg = math.degrees(1.5 * speed / max(sky[2], 100.0))   # ADS-B positions are a second or two old
    sigma = f * math.radians(math.hypot(cam.sigma_deg, lag_deg))
    in_view = _phi((w / 2 - at[0]) / sigma) - _phi((-w / 2 - at[0]) / sigma)
    if cam.elevation_deg is not None:
        in_view *= _phi((h / 2 - at[1]) / sigma) - _phi((-h / 2 - at[1]) / sigma)
    else:
        in_view *= 0.5   # the camera may be looking over or under it
    width = f * span_m(tr) / sky[2]
    density = []
    for b in boxes:
        x0, y0, x1, y1 = b["box_xyxy"]
        d = _pdf((x0 + x1) / 2 - w / 2 - at[0], sigma) * w
        if cam.elevation_deg is not None:
            d *= _pdf((y0 + y1) / 2 - h / 2 - at[1], sigma) * h
        d *= _pdf(math.log(max(x1 - x0, 1.0) / width), SIZE_SIGMA_LN) * SIZE_RANGE_LN
        density.append(d * LABEL_GIVEN_AIRCRAFT.get(b["label"], 0.0) / max(in_view, 1e-6))
    return _View(in_view * p_detect(width) * CLEAR_SKY, density, dark)


def camera_ll(camera: dict[str, Any] | None, st: Station, tracks: Iterable[Track], clock_offset_s: float = 0.0
              ) -> tuple[dict[str, float], float]:
    """Log-likelihood ratio per ICAO address in view of the camera, and the ratio for every other aircraft."""
    if not camera or not camera.get("model") or camera.get("detections") is None:
        return {}, 0.0
    w, h = camera["size"]
    cam = CameraModel(**camera["model"]).scaled(w)
    boxes = camera["detections"]
    t = camera["t"] - clock_offset_s
    views: dict[str, _View] = {}
    for tr in tracks:
        if tr.points and tr.t_start - 30 <= t <= tr.t_end + 30:
            v = _view(tr, st, t, cam, h, boxes, bool(camera.get("dark")))
            if v is not None:
                views[tr.icao24] = v
    chance = [FALSE_BOXES.get(b["label"], 0.3) for b in boxes]
    known = [sum(v.p_found * v.density[i] for v in views.values()) for i in range(len(boxes))]
    everything = [c + k for c, k in zip(chance, known)]
    unknown = (1 - UNKNOWN_SEEN) + UNKNOWN_SEEN * sum(LABEL_GIVEN_AIRCRAFT.get(b["label"], 0.0) / e for b, e in zip(boxes, everything))
    out = {}
    for icao, v in views.items():
        # the other known aircraft explain a box equally well whichever of them made the sound
        rest = [max(e - v.p_found * d, c) for e, d, c in zip(everything, v.density, chance)]
        out[icao] = max(-MAX_LL, min(MAX_LL, math.log(v.likelihood(rest) / unknown)))
    return out, max(-MAX_LL, min(MAX_LL, -math.log(unknown)))


def apply_camera(ev: Any, st: Station, tracks: Iterable[Track], cands: list[Any]) -> None:
    """Add the camera's evidence to scored candidates. An aircraft outside the frame gets the same ratio as one
    that could not have been found, so a box nobody accounts for still favours an unidentified source."""
    if not ev.camera or not cands:
        return
    lls, elsewhere = camera_ll(ev.camera, st, tracks, st.clock_offset_s)
    for c in cands:
        ll = lls.get(c.icao24, elsewhere)
        c.ll_camera = round(ll, 3)
        c.log_likelihood += ll


def camera_note(ll: float) -> str | None:
    if ll >= 1.0:
        return "the camera saw an aircraft where this one should be"
    if ll <= -0.7:
        return "camera disagrees with the matched aircraft: it should have been in view and was not found there"
    return None

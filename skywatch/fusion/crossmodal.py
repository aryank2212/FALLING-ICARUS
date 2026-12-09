"""Cross-modal verification (bold extension #8).

If the camera sees an aircraft, its apparent size and position in frame
should agree with the ADS-B-predicted range and bearing. A large mismatch is
an anomaly worth a human look (wrong match, spoofed ADS-B, or a different object).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from ..geo import angle_diff_deg

# Typical wingspans (m) per acoustic class; coarse but adequate for a 3x sanity check.
TYPICAL_SPAN_M = {"jet": 35.0, "prop": 12.0, "helicopter": 11.0, "drone": 0.5}


@dataclass
class CameraModel:
    heading_deg: float      # azimuth of the optical axis
    hfov_deg: float         # horizontal field of view
    width_px: int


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check(bbox_x0: float, bbox_x1: float, cam: CameraModel, adsb_range_m: float,
          adsb_bearing_deg: float, cls: str, size_tolerance: float = 3.0,
          azimuth_tolerance_deg: float = 10.0) -> CrossModalCheck:
    px_per_deg = cam.width_px / cam.hfov_deg
    span = TYPICAL_SPAN_M.get(cls, 20.0)
    exp_w = math.degrees(2 * math.atan(span / (2 * max(adsb_range_m, 1.0)))) * px_per_deg
    obs_w = max(bbox_x1 - bbox_x0, 1.0)
    ratio = obs_w / max(exp_w, 1e-6)
    cx = (bbox_x0 + bbox_x1) / 2
    obs_az = (cam.heading_deg + (cx - cam.width_px / 2) / px_per_deg) % 360
    az_err = angle_diff_deg(obs_az, adsb_bearing_deg)
    reasons = []
    if not (1 / size_tolerance <= ratio <= size_tolerance):
        reasons.append(f"apparent size {obs_w:.0f}px vs expected {exp_w:.1f}px (x{ratio:.1f})")
    if abs(az_err) > azimuth_tolerance_deg:
        reasons.append(f"azimuth off by {az_err:.1f} deg")
    return CrossModalCheck(round(exp_w, 2), obs_w, round(ratio, 2), round(adsb_bearing_deg, 1),
                           round(obs_az, 1), round(az_err, 1), not reasons, reasons)

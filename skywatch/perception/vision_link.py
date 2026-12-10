"""Node keyframes -> gated detection -> cross-modal check (#23, #24).

A node may attach a small JPEG keyframe (``image_crop_b64``, <= 64 KB) to an event. On arrival:

1. **Gate** (`trigger.should_run_vision`): run the expensive detector only when an aircraft-like
   sound or an ADS-B aircraft nearby makes it worthwhile.
2. **Detect** airborne objects (RF-DETR from ``.[vision]``; COCO airplane / bird / kite). People
   and every other class are never reported (rfdetr_tool maps only airborne and vehicle labels).
3. **Cross-check** with the camera calibration (``<data_dir>/cameras.json``): if the event matched
   an ADS-B track, the box's azimuth and apparent size must agree with that aircraft's bearing and
   range at emission time (`fusion/crossmodal.py`). A mismatch is noted on the event for a human:
   wrong match, spoofed ADS-B, or a different object.

cameras.json::

    {"phone-1": {"heading_deg": 210, "hfov_deg": 66, "width_px": 640}}

Without a detector or a calibration the steps that need them are skipped and say so.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..fusion.crossmodal import CameraModel, check
from ..models import AcousticEvent, Station, Track
from .trigger import TriggerPolicy, should_run_vision

AIRBORNE = {"aircraft", "bird", "unknown_airborne"}


def load_cameras(path: str | Path) -> dict[str, CameraModel]:
    p = Path(path)
    if not p.exists():
        return {}
    out = {}
    for node, d in json.loads(p.read_text()).items():
        try:
            out[node] = CameraModel(float(d["heading_deg"]) % 360, float(d["hfov_deg"]), int(d["width_px"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _default_detector(image: Any) -> list[Any]:
    from .rfdetr_tool import detect
    return detect(image)


def process_keyframe(ev: AcousticEvent, st: Station, events: list[AcousticEvent], tracks: list[Track],
                     cameras: dict[str, CameraModel], match_icao: str | None, c: float = 343.0,
                     detector: Callable[[Any], list[Any]] | None = None,
                     policy: TriggerPolicy | None = None) -> dict[str, Any] | None:
    if not ev.image_crop_b64:
        return None
    out: dict[str, Any] = {"event_id": ev.event_id, "node_id": ev.node_id}
    run, why = should_run_vision(ev.t_obs - st.clock_offset_s, st, events, tracks, policy)
    out["gate"] = why
    if not run:
        out["status"] = "skipped by gate"
        return out
    try:
        from PIL import Image
        raw = ev.image_crop_b64.split(",", 1)[-1]
        im = Image.open(io.BytesIO(base64.b64decode(raw, validate=True))).convert("RGB")
    except Exception as e:  # untrusted input: report, never crash the event path
        out["status"] = f"unreadable keyframe ({type(e).__name__})"
        return out
    out["image_size"] = list(im.size)
    try:
        dets = (detector or _default_detector)(im)
    except RuntimeError as e:
        out["status"] = f"no detector: {e}"
        return out
    air = sorted((d for d in dets if d.label in AIRBORNE), key=lambda d: -d.confidence)
    out["detections"] = [d.to_dict() for d in air]
    out["status"] = "detected" if air else "nothing airborne in frame"
    cam = cameras.get(ev.node_id)
    if not air or cam is None or not match_icao:
        if air and cam is None:
            out["crossmodal"] = "no camera calibration for this node (cameras.json)"
        return out
    tr = next((t for t in tracks if t.icao24 == match_icao), None)
    if tr is None:
        return out
    from ..fusion.sound_delay import emission_time
    em = emission_time(tr, st, ev.t_obs - st.clock_offset_s, c)
    if em is None:
        return out
    brg = tr.bearing_from(em.t_emit, st)
    if brg is None:
        return out
    # scale the box if the keyframe is not the calibrated width (crops are often resized)
    k = cam.width_px / im.size[0]
    x0, _, x1, _ = air[0].box_xyxy
    cls = "jet" if tr.expected_class in (None, "jet") else tr.expected_class
    res = check(x0 * k, x1 * k, cam, em.slant_range_m, brg, cls)
    out["crossmodal"] = {**res.to_dict(), "icao24": match_icao}
    return out

"""Node keyframes -> gated detection -> evidence for matching (#23, #24).

A node may attach a small JPEG keyframe (``image_crop_b64``, <= 64 KB) to an event:

1. **Gate** (`trigger.should_run_vision`): run the expensive detector only when an aircraft-like
   sound or an ADS-B aircraft nearby makes it worthwhile.
2. **Detect** airborne objects (RF-DETR from ``.[vision]``; COCO airplane / bird / kite). People
   and every other class are never reported.
3. **Remember** the boxes, the time and the camera calibration on the event (``AcousticEvent.camera``).
   Matching then uses them like any other evidence (`fusion/crossmodal.py`). The pixels are dropped:
   they are never written to disk, to the database or into a report.

The calibration is ``<data_dir>/cameras.json``; ``skywatch camera`` writes it::

    {"phone-1": {"heading_deg": 210, "elevation_deg": 35, "hfov_deg": 66, "width_px": 1920, "sigma_deg": 3}}

Only heading, field of view and width are required. Without a detector or a calibration the steps that
need them are skipped and say so.

Detection takes seconds on a CPU, so live mode runs it in ``KeyframeWorker``: the node gets its answer and
other events keep flowing meanwhile. The event waits 135 s for its final decision, which then includes the
camera.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import math
import queue
import threading
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..fusion.crossmodal import CameraModel, check, sky_position, span_m
from ..models import AcousticEvent, Station, Track
from .trigger import TriggerPolicy, should_run_vision

AIRBORNE = {"aircraft", "bird", "unknown_airborne"}
MAX_PIXELS = 9_000_000      # a 64 KB JPEG can claim to be enormous; 4K is 8.3 MP
MAX_BOXES = 20
DARK_LUMA = 40              # mean brightness (0..255) below which "nothing found" means nothing
Detector = Callable[[Any], list[Any]]


def camera_from_dict(d: dict[str, Any]) -> CameraModel:
    """Validated camera; raises KeyError, TypeError or ValueError."""
    el = d.get("elevation_deg")
    cam = CameraModel(float(d["heading_deg"]) % 360, float(d["hfov_deg"]), int(d["width_px"]),
                      None if el is None else float(el), float(d.get("roll_deg", 0.0)), float(d.get("sigma_deg", 5.0)))
    if not all(math.isfinite(v) for v in (cam.heading_deg, cam.hfov_deg, cam.roll_deg, cam.sigma_deg, cam.elevation_deg or 0.0)):
        raise ValueError("camera values must be finite")
    if not (5 <= cam.hfov_deg <= 140 and cam.width_px >= 16 and 0 < cam.sigma_deg <= 45 and abs(cam.elevation_deg or 0.0) <= 90):
        raise ValueError("camera values out of range")
    return cam


def load_cameras(path: str | Path) -> dict[str, CameraModel]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        entries = json.loads(p.read_text())
    except ValueError:
        return {}
    out = {}
    for node, d in entries.items() if isinstance(entries, dict) else []:
        try:
            out[node] = camera_from_dict(d)
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return out


def _default_detector(image: Any) -> list[Any]:
    from .rfdetr_tool import detect
    return detect(image)


def look(image_b64: str, t: float, cam: CameraModel | None, detector: Detector | None = None
         ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Decode and detect. Returns (public result, observation for ``AcousticEvent.camera`` or None)."""
    out: dict[str, Any] = {}
    try:
        from PIL import Image
        raw = image_b64.split(",", 1)[-1]
        src = Image.open(io.BytesIO(base64.b64decode(raw, validate=True)), formats=("JPEG", "PNG", "WEBP"))
        if src.width * src.height > MAX_PIXELS or min(src.size) < 16:
            out["status"] = f"unusable keyframe size {src.width}x{src.height}"
            return out, None
        im = src.convert("RGB")
    except (OSError, ValueError, binascii.Error, SyntaxError) as e:   # untrusted input: report, never crash the event path
        out["status"] = f"unreadable keyframe ({type(e).__name__})"
        return out, None
    out["image_size"] = list(im.size)
    try:
        dets = (detector or _default_detector)(im)
    except Exception as e:  # noqa: BLE001 - a missing or failing detector must not cost us the event
        out["status"] = f"no detector: {e}"[:300]
        return out, None
    air = sorted((d for d in dets if d.label in AIRBORNE), key=lambda d: -d.confidence)[:MAX_BOXES]
    out["detections"] = [d.to_dict() for d in air]
    out["status"] = "detected" if air else "nothing airborne in frame"
    if cam is None:
        out["crossmodal"] = "no camera calibration for this node (cameras.json)"
    small = im.convert("L").resize((32, 32))
    obs = {"t": t, "size": list(im.size), "dark": sum(small.tobytes()) / 1024 < DARK_LUMA,
           "model": asdict(cam) if cam else None,
           "detections": [{"label": d.label, "confidence": d.confidence, "box_xyxy": [round(float(v), 1) for v in d.box_xyxy]}
                          for d in air]}
    return out, obs


def compare(ev: AcousticEvent, st: Station, tracks: list[Track], icao: str | None) -> dict[str, Any] | None:
    """The box that fits the matched aircraft best, for the report and the dashboard."""
    c = ev.camera
    if not c or not c.get("model") or not c.get("detections") or not icao:
        return None
    w, h = c["size"]
    cam = CameraModel(**c["model"]).scaled(w)
    t = c["t"] - st.clock_offset_s
    tr = next((x for x in tracks if x.icao24 == icao and x.points and x.t_start - 30 <= t <= x.t_end + 30), None)
    sky = sky_position(tr, st, t) if tr else None
    if tr is None or sky is None:
        return None
    best = None
    for d in c["detections"]:
        if d["label"] == "bird" and any(x["label"] == "aircraft" for x in c["detections"]):
            continue
        x0, y0, x1, y1 = d["box_xyxy"]
        res = check(x0, x1, cam, sky[2], sky[0], tr.expected_class or "jet", span_m=span_m(tr),
                    y_offset=(y0 + y1) / 2 - h / 2, adsb_elevation_deg=sky[1])
        if best is None or (len(res.reasons), abs(res.azimuth_error_deg)) < (len(best.reasons), abs(best.azimuth_error_deg)):
            best = res
    return {**best.to_dict(), "icao24": icao} if best else None


def frame_time(ev: AcousticEvent) -> float:
    """When the photo was taken, on the node's clock. Nodes that do not say took it at the loudness peak."""
    return float((ev.camera or {}).get("t", ev.t_obs))


def process_keyframe(ev: AcousticEvent, st: Station, events: list[AcousticEvent], tracks: list[Track],
                     cameras: dict[str, CameraModel], detector: Detector | None = None,
                     policy: TriggerPolicy | None = None) -> dict[str, Any] | None:
    """Gate and detect in this thread. Sets ``ev.camera``, so call it before matching."""
    if not ev.image_crop_b64:
        return None
    out: dict[str, Any] = {"event_id": ev.event_id, "node_id": ev.node_id}
    run, why = should_run_vision(ev.t_obs - st.clock_offset_s, st, events, tracks, policy)
    out["gate"] = why
    if not run:
        out["status"], ev.camera = "skipped by gate", None
        return out
    seen, ev.camera = look(ev.image_crop_b64, frame_time(ev), cameras.get(ev.node_id), detector)
    return out | seen


class KeyframeWorker:
    """Runs the detector on one frame at a time, outside every lock.

    ``on_done(event_id, result, observation)`` is called from the worker thread. The queue is short on purpose:
    frames wait in memory only, and a frame that would be looked at after the event is final is of no use."""

    def __init__(self, on_done: Callable[[str, dict[str, Any], dict[str, Any] | None], None], size: int = 16):
        self._queue: queue.Queue[tuple[str, str, float, CameraModel | None, Detector | None, dict[str, Any]]] = queue.Queue(size)
        self._on_done = on_done
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def submit(self, event_id: str, image_b64: str, t: float, cam: CameraModel | None, detector: Detector | None,
               result: dict[str, Any]) -> bool:
        """False when too many frames are waiting; the event is then decided without its camera."""
        try:
            self._queue.put_nowait((event_id, image_b64, t, cam, detector, result))
        except queue.Full:
            return False
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, daemon=True, name="skywatch-camera")
                self._thread.start()
        return True

    def _work(self) -> None:
        while True:
            event_id, image, t, cam, detector, result = self._queue.get()
            try:
                seen, obs = look(image, t, cam, detector)
                self._on_done(event_id, result | seen, obs)
            except Exception as e:  # noqa: BLE001 - keep the worker alive
                print(f"[camera] {event_id}: {type(e).__name__}: {e}")
            finally:
                del image
                self._queue.task_done()

    def join(self) -> None:
        """Wait until every submitted frame has been handled (tests)."""
        self._queue.join()

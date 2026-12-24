"""RF-DETR closed-set detection on keyframes (pip install 'skywatch[vision]').

COCO has 'airplane' and 'bird' but no 'drone' or 'helicopter': about a third of real helicopters are
reported as 'airplane' and the rest are missed (docs/vision-evaluation.md), so read 'aircraft' as 'some
aircraft'. The agent receives these structured detections, never raw video.

The network shrinks its input to 384 px, which erases a distant aircraft. ``detect`` therefore also looks
at overlapping full-resolution tiles and merges the results.

    SKYWATCH_RFDETR           nano (default) | small | medium | large. Weights and code are Apache-2.0.
    SKYWATCH_RFDETR_WEIGHTS   path to a checkpoint, for machines without internet or a fine-tuned model
"""

from __future__ import annotations

import importlib
import os
import threading
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

COCO_TO_SKYWATCH = {"airplane": "aircraft", "bird": "bird", "kite": "unknown_airborne", "car": "vehicle",
                    "truck": "vehicle", "bus": "vehicle", "motorcycle": "vehicle"}
VARIANTS = ("nano", "small", "medium", "large")   # XL and 2XL have a different, non-free licence
TILE, OVERLAP = 384, 0.4                          # small aircraft are often missed close to a tile border
MAX_TILES = 40
_LOCK = threading.Lock()                          # one frame at a time: the model is shared between threads

Box = tuple[float, float, float, float]


@dataclass
class Detection:
    label: str
    raw_label: str
    confidence: float
    box_xyxy: Box
    model: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def variant() -> str:
    v = os.environ.get("SKYWATCH_RFDETR", "").strip().lower() or "nano"
    if v not in VARIANTS:
        raise RuntimeError(f"SKYWATCH_RFDETR must be one of {', '.join(VARIANTS)}")
    return v


@lru_cache(maxsize=1)
def _model() -> tuple[Any, dict[int, str]]:
    """(model, COCO category id -> name). Raises RuntimeError with the actual reason when it cannot be used."""
    try:
        import rfdetr
    except ImportError as e:
        raise RuntimeError("RF-DETR not installed: pip install 'skywatch[vision]'") from e
    names = None
    for module in ("rfdetr.assets.coco_classes", "rfdetr.util.coco_classes"):   # moved in 1.6, old name gone in 1.9
        try:
            names = importlib.import_module(module).COCO_CLASSES
            break
        except (ImportError, AttributeError):
            continue
    if names is None:
        raise RuntimeError("this RF-DETR version is not supported: its COCO class list was not found")
    name = variant()
    cls = getattr(rfdetr, f"RFDETR{name.capitalize()}", None)
    if cls is None:
        raise RuntimeError(f"this RF-DETR version has no '{name}' model; upgrade with pip install -U rfdetr")
    weights = os.environ.get("SKYWATCH_RFDETR_WEIGHTS")
    try:
        return cls(**({"pretrain_weights": weights} if weights else {})), dict(names)
    except Exception as e:  # noqa: BLE001 - download refused, damaged file, out of memory
        raise RuntimeError(f"RF-DETR could not be loaded ({type(e).__name__}: {str(e)[:200]})") from e


def _starts(size: int, tile: int) -> list[int]:
    if size <= tile:
        return [0]
    step = int(tile * (1 - OVERLAP))
    return sorted({min(s, size - tile) for s in range(0, size - int(tile * OVERLAP), step)})


def tiles(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Overlapping crop boxes that cover the image; none when it is hardly larger than one tile."""
    t = TILE
    if max(w, h) <= 1.25 * t:
        return []
    while len(_starts(w, t)) * len(_starts(h, t)) > MAX_TILES:
        t = int(t * 1.15)
    return [(x, y, min(x + t, w), min(y + t, h)) for y in _starts(h, t) for x in _starts(w, t)]


def _cut(box: Box, tile: tuple[int, int, int, int], w: int, h: int, edge: float = 2.0) -> bool:
    """Is the box cut off by a tile border inside the image? The neighbouring tile or the full view has all of it."""
    return ((tile[0] > 0 and box[0] <= tile[0] + edge) or (tile[1] > 0 and box[1] <= tile[1] + edge)
            or (tile[2] < w and box[2] >= tile[2] - edge) or (tile[3] < h and box[3] >= tile[3] - edge))


def merge(dets: list[Detection]) -> list[Detection]:
    """Drop repeats of the same object: boxes that overlap, or lie mostly inside a more certain one.
    A distant aircraft is often seen as a bird in one tile and as an aircraft in the next; aircraft wins, because the
    reverse did not happen on real bird photos."""
    out: list[Detection] = []
    for d in sorted(dets, key=lambda d: (d.label != "aircraft", -d.confidence)):
        a = d.box_xyxy
        for o in out:
            b = o.box_xyxy
            inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if inter > 0.5 * small:
                break
        else:
            out.append(d)
    return out


def detect(image: Any, threshold: float = 0.4, tiled: bool = True) -> list[Detection]:
    """image: PIL.Image or numpy array (H, W, 3)."""
    from PIL import Image
    im = image if isinstance(image, Image.Image) else Image.fromarray(image)
    im = im.convert("RGB")
    w, h = im.size
    parts = [(0, 0, w, h), *(tiles(w, h) if tiled else [])]
    out = []
    with _LOCK:
        model, classes = _model()
        for part in parts:
            det = model.predict(im if part == parts[0] else im.crop(part), threshold=threshold)
            for box, cid, conf in zip(det.xyxy, det.class_id, det.confidence):
                raw = classes.get(int(cid))
                if raw not in COCO_TO_SKYWATCH:
                    continue
                x0, y0, x1, y1 = (float(v) for v in box)
                b = (x0 + part[0], y0 + part[1], x1 + part[0], y1 + part[1])
                if part == parts[0] or not _cut(b, part, w, h):
                    out.append(Detection(COCO_TO_SKYWATCH[raw], raw, round(float(conf), 3), b, f"rf-detr-{variant()}"))
    return merge(out)

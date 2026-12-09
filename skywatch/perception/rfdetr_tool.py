"""RF-DETR closed-set detection on keyframes (pip install 'skywatch[vision]').

COCO has 'airplane' and 'bird' but no 'drone' or 'helicopter'. Out of the box,
treat 'airplane' as 'some aircraft' and fine-tune on a drone dataset for more.
The agent receives these structured detections, never raw video.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

COCO_TO_SKYWATCH = {"airplane": "aircraft", "bird": "bird", "kite": "unknown_airborne", "car": "vehicle",
                    "truck": "vehicle", "bus": "vehicle", "motorcycle": "vehicle"}


@dataclass
class Detection:
    label: str
    raw_label: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]
    model: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@lru_cache(maxsize=1)
def _model():
    try:
        from rfdetr import RFDETRBase
        from rfdetr.util.coco_classes import COCO_CLASSES
    except ImportError as e:
        raise RuntimeError("RF-DETR not installed: pip install 'skywatch[vision]'") from e
    return RFDETRBase(), COCO_CLASSES


def detect(image: Any, threshold: float = 0.4) -> list[Detection]:
    """image: PIL.Image or numpy array (H, W, 3)."""
    model, classes = _model()
    det = model.predict(image, threshold=threshold)
    out = []
    for box, cid, conf in zip(det.xyxy, det.class_id, det.confidence):
        raw = classes[int(cid)] if isinstance(classes, dict) else classes[int(cid)]
        if raw in COCO_TO_SKYWATCH:
            x0, y0, x1, y1 = (float(v) for v in box)
            out.append(Detection(COCO_TO_SKYWATCH[raw], raw, round(float(conf), 3), (x0, y0, x1, y1), "rf-detr-base"))
    return out

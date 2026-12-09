"""Grounding DINO open-vocabulary queries, on demand only (it is slow).

Example: query(image, ["contrail", "unknown rotorcraft", "quadcopter drone"]).
Uses the Hugging Face transformers port (pip install 'skywatch[vision]').
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from .rfdetr_tool import Detection

MODEL_ID = "IDEA-Research/grounding-dino-tiny"


@lru_cache(maxsize=1)
def _model():
    try:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as e:
        raise RuntimeError("transformers/torch not installed: pip install 'skywatch[vision]'") from e
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).eval()
    return proc, model, torch


def query(image: Any, phrases: list[str], box_threshold: float = 0.35, text_threshold: float = 0.25) -> list[Detection]:
    proc, model, torch = _model()
    text = ". ".join(p.strip().lower() for p in phrases) + "."
    inputs = proc(images=image, text=text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    h, w = (image.size[1], image.size[0]) if hasattr(image, "size") else image.shape[:2]
    res = proc.post_process_grounded_object_detection(outputs, inputs.input_ids, threshold=box_threshold,
                                                      text_threshold=text_threshold, target_sizes=[(h, w)])[0]
    labels = res.get("text_labels", res.get("labels"))
    out = []
    for b, s, lbl in zip(res["boxes"], res["scores"], labels):
        x0, y0, x1, y1 = (float(v) for v in b)
        out.append(Detection(str(lbl), str(lbl), round(float(s), 3), (x0, y0, x1, y1), "grounding-dino-tiny"))
    return out

"""`skywatch vision-eval`: measure aircraft detection and face blurring on real photos (Open Images)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def run(a: argparse.Namespace) -> int:
    from ..eval import vision_eval as v
    print(f"downloading labels and photos to {a.photos} (Open Images; about 400 MB; some show people, delete the folder afterwards)")
    chosen, boxes = v.fetch(Path(a.photos), a.split)
    out: dict[str, Any] = {"split": a.split}
    if "faces" in a.parts:
        from ..imaging.clean import detect_faces
        out["faces"] = v.eval_faces(Path(a.photos), chosen, boxes, detect_faces, a.limit)
    if {"detect", "distance"} & set(a.parts):
        from ..perception.rfdetr_tool import _model, detect, variant
        try:
            _model()
        except RuntimeError as e:
            print(e)
            return 2
        out["model"] = f"rf-detr-{variant()}"
        if "detect" in a.parts:
            out["detect"] = v.eval_detect(Path(a.photos), chosen, boxes, detect, a.limit)
        if "distance" in a.parts:
            out["distance"] = v.eval_distance(Path(a.photos), chosen, boxes, detect, a.limit)
    print(json.dumps(out, indent=2))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("vision-eval", help="measure aircraft detection and face blurring on real photos")
    p.add_argument("--photos", required=True, help="folder for the downloaded photos")
    p.add_argument("--parts", nargs="+", choices=["detect", "distance", "faces"], default=["detect", "distance", "faces"])
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--limit", type=int, help="at most this many photos per class")
    p.set_defaults(fn=run)

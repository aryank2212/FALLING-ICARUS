"""Measure the camera side on real photos (`skywatch vision-eval`), kept apart from the simulated results.

Photos come from Open Images V7 (annotations by Google LLC, CC BY 4.0; images are listed as CC BY 2.0). They
are downloaded to a folder you choose, never shipped with SKYWATCH, and only totals are reported: several
hundred of them show people. Delete the folder when you are done.

* **detect**: how often RF-DETR finds aircraft, helicopters and birds, and how often it sees one that is not there.
* **distance**: real aircraft photos shrunk onto a plain sky, to see how small an aircraft may get. This is
  semi-synthetic: real pixels, artificial distance and a clean background.
* **faces**: how many labelled faces the privacy blur covers, and how much else it blurs.

The face settings were chosen on the validation split. Results are reported on the test split.
"""

from __future__ import annotations

import csv
import io
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LABELS = "https://storage.googleapis.com/openimages/v5/{split}-annotations-bbox.csv"
PHOTO = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
CLASSES = {"/m/0cmf2": "airplane", "/m/09ct_": "helicopter", "/m/015p6": "bird", "/m/0dzct": "face"}
SAMPLE = {"airplane": 150, "helicopter": 80, "bird": 120, "face": 400, "none": 150}
WIDTHS_PX = (6, 10, 16, 24, 36, 56)
FRAME = (1280, 720)

Boxes = dict[str, list[tuple[str, float, float, float, float]]]


def _get(url: str, to: Path) -> None:
    import httpx
    if to.exists():
        return
    with httpx.stream("GET", url, timeout=120) as r:
        r.raise_for_status()
        tmp = to.with_name(to.name + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
        tmp.replace(to)


def select(labels: Path, seed: int = 0) -> tuple[dict[str, list[str]], Boxes]:
    """Photo ids per class. Photos with grouped, drawn or inside-view objects of the class are left out."""
    boxes: Boxes = defaultdict(list)
    unusable: dict[str, set[str]] = defaultdict(set)
    ids = set()
    with labels.open(newline="") as f:
        for r in csv.DictReader(f):
            if not re.fullmatch(r"[0-9a-f]{16}", r["ImageID"]):   # becomes a file name
                continue
            ids.add(r["ImageID"])
            c = CLASSES.get(r["LabelName"])
            if c:
                boxes[r["ImageID"]].append((c, float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"])))
                if "1" in (r["IsGroupOf"], r["IsDepiction"], r["IsInside"]):
                    unusable[r["ImageID"]].add(c)
    by: dict[str, list[str]] = defaultdict(list)
    for i in sorted(ids):
        have = {b[0] for b in boxes.get(i, [])}
        for c in have - unusable[i]:
            by[c].append(i)
        if not have:
            by["none"].append(i)
    return {c: random.Random(seed).sample(by[c], min(n, len(by[c]))) for c, n in SAMPLE.items()}, boxes


def fetch(folder: Path, split: str) -> tuple[dict[str, list[str]], Boxes]:
    folder.mkdir(parents=True, exist_ok=True)
    labels = folder / f"{split}.csv"
    _get(LABELS.format(split=split), labels)
    chosen, boxes = select(labels)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda i: _get(PHOTO.format(split=split, id=i), folder / f"{i}.jpg"), sorted({i for v in chosen.values() for i in v})))
    return chosen, boxes


def as_keyframe(im: Image.Image, width: int = 640) -> Image.Image:
    """Resized and compressed the way a node sends it."""
    im = im.convert("RGB").resize((width, max(1, round(im.height * width / im.width))), Image.Resampling.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=75)
    return Image.open(b).convert("RGB")


def _hit(box: Any, truth: list[tuple[float, float, float, float]], w: int, h: int) -> bool:
    cx, cy = (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h
    return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in truth)


def eval_detect(folder: Path, chosen: dict[str, list[str]], boxes: Boxes, detect: Any, limit: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in ("airplane", "helicopter", "bird", "none"):
        n = air = bird = 0
        for i in chosen[c][:limit]:
            im = as_keyframe(Image.open(folder / f"{i}.jpg"))
            found = [d for d in detect(im) if d.label in ("aircraft", "bird")]
            truth = [b[1:] for b in boxes.get(i, []) if b[0] == c]
            if c != "none":
                found = [d for d in found if _hit(d.box_xyxy, truth, *im.size)]
            n += 1
            air += any(d.label == "aircraft" for d in found)
            bird += any(d.label == "bird" for d in found)
        out[c] = {"photos": n, "called_aircraft": round(air / max(n, 1), 3), "called_bird": round(bird / max(n, 1), 3)}
    return out


def cutouts(folder: Path, chosen: dict[str, list[str]], boxes: Boxes) -> list[tuple[Image.Image, int, int, np.ndarray]]:
    """(crop, object width, margin, sky colour) of single aircraft with nothing but sky around them."""
    out = []
    for i in chosen["airplane"]:
        b = [x for x in boxes[i] if x[0] == "airplane"]
        if len(b) != 1:
            continue
        im = Image.open(folder / f"{i}.jpg").convert("RGB")
        x0, y0, x1, y1 = (round(v * k) for v, k in zip(b[0][1:], (im.width, im.height) * 2))
        m = int(0.12 * (x1 - x0)) + 4
        if x0 < m or y0 < m or x1 + m > im.width or y1 + m > im.height:
            continue
        a = np.asarray(im.crop((x0 - m, y0 - m, x1 + m, y1 + m)))
        q = max(3, m // 2)
        ring = np.concatenate([p.reshape(-1, 3) for p in (a[:q], a[-q:], a[:, :q], a[:, -q:])])
        if float(np.max(np.std(ring, axis=0))) <= 14:
            out.append((Image.fromarray(a), x1 - x0, m, ring.mean(0)))
    return out


def eval_distance(folder: Path, chosen: dict[str, list[str]], boxes: Boxes, detect: Any, limit: int | None = None, places: int = 3) -> dict[str, Any]:
    from PIL import ImageFilter
    src = cutouts(folder, chosen, boxes)[:limit]
    rng = np.random.default_rng(1)
    out: dict[str, Any] = {"aircraft": len(src), "places_each": places, "found_by_width_px": {}}
    for w in WIDTHS_PX:
        hits = {"tiled": 0, "whole_frame": 0}
        for im, obj_w, m, sky in src * places:   # where it falls relative to the tiles matters
            k = w / obj_w
            s = im.resize((max(3, round(im.width * k)), max(3, round(im.height * k))), Image.Resampling.LANCZOS)
            frame = Image.fromarray(np.clip(rng.normal(sky, 2, (FRAME[1], FRAME[0], 3)), 0, 255).astype(np.uint8))
            e = round(m * k / 2)
            mask = Image.new("L", s.size, 255)
            if e > 1:
                mask = Image.new("L", s.size, 0)
                mask.paste(255, (e, e, s.width - e, s.height - e))
                mask = mask.filter(ImageFilter.GaussianBlur(e / 2))
            x, y = int(rng.integers(40, FRAME[0] - s.width - 40)), int(rng.integers(40, FRAME[1] - s.height - 40))
            frame.paste(s, (x, y), mask)
            frame = as_keyframe(frame, FRAME[0])
            near = [((x - 4) / FRAME[0], (y - 4) / FRAME[1], (x + s.width + 4) / FRAME[0], (y + s.height + 4) / FRAME[1])]
            for how, tiled in (("tiled", True), ("whole_frame", False)):
                hits[how] += any(d.label == "aircraft" and _hit(d.box_xyxy, near, *FRAME) for d in detect(frame, tiled=tiled))
        out["found_by_width_px"][w] = {k2: round(v / max(len(src) * places, 1), 3) for k2, v in hits.items()}
    return out


def _covered(im: Image.Image, blur: list[tuple[int, int, int, int]], faces: list[tuple[float, float, float, float]], pad: float = 0.25
             ) -> tuple[int, float]:
    """(faces at least 60% covered, share of the picture blurred that is not a labelled face)."""
    m = np.zeros((im.height, im.width), bool)
    for x0, y0, x1, y1 in blur:
        px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)   # as blur_boxes does
        m[max(0, y0 - py):max(0, y1 + py), max(0, x0 - px):max(0, x1 + px)] = True
    n, face = 0, np.zeros_like(m)
    for a, b, c, d in faces:
        x0, y0 = int(a * im.width), int(b * im.height)
        x1, y1 = max(x0 + 1, round(c * im.width)), max(y0 + 1, round(d * im.height))
        n += bool(m[y0:y1, x0:x1].mean() >= 0.6)
        face[y0:y1, x0:x1] = True
    return n, float((m & ~face).mean())


def eval_faces(folder: Path, chosen: dict[str, list[str]], boxes: Boxes, detect_faces: Any, limit: int | None = None) -> dict[str, Any]:
    def one(i: str) -> tuple[int, int, float]:
        im = Image.open(folder / f"{i}.jpg").convert("RGB")
        faces = [b[1:] for b in boxes.get(i, []) if b[0] == "face"]
        n, extra = _covered(im, detect_faces(im), faces)
        return n, len(faces), extra
    rows = [one(i) for i in chosen["face"][:limit]]
    without = [one(i) for i in chosen["none"][:limit]]
    faces = sum(r[1] for r in rows)
    return {"photos": len(rows), "faces": faces, "covered": round(sum(r[0] for r in rows) / max(faces, 1), 3),
            "photos_fully_covered": round(sum(r[0] == r[1] for r in rows) / max(len(rows), 1), 3),
            "extra_blur": round(float(np.mean([r[2] for r in rows])), 3),
            "photos_without_faces": len(without), "extra_blur_without_faces": round(float(np.mean([r[2] for r in without])), 3)}

"""Image cleaner.

Two jobs:
* enhance: make faint text, signs and dark regions readable for analysis
  (autocontrast / local histogram equalisation, denoise, unsharp mask).
* privacy: produce a shareable copy with ALL metadata stripped, faces blurred,
  and any extra regions (screens, documents, number plates) blurred.

Face detection uses YuNet (MIT, OpenCV model zoo), vendored in skywatch/data/models
with a pinned hash. It finds visible frontal and near-profile faces down to ~10 px;
it misses heavily occluded or tiny faces, so privacy mode also accepts manual regions.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import IO

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .core import norm_box

YUNET = Path(__file__).resolve().parent.parent / "data" / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


@lru_cache(maxsize=1)
def _detector():
    import cv2
    if hashlib.sha256(YUNET.read_bytes()).hexdigest() != YUNET_SHA256:
        raise RuntimeError("face model hash mismatch; refusing to load")
    return cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6, 0.3, 5000)


def detect_faces(im: Image.Image, tile: int = 1280) -> list[tuple[int, int, int, int]]:
    """Face boxes (x0, y0, x1, y1) in pixels. Large images are scanned in overlapping
    tiles at full resolution so small faces in crowds are not lost to downscaling."""
    det = _detector()
    arr = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()  # RGB -> BGR
    h, w = arr.shape[:2]
    boxes: list[tuple[int, int, int, int]] = []
    step = int(tile * 0.8)
    ys = range(0, max(h - tile, 0) + 1, step) if h > tile else [0]
    xs = range(0, max(w - tile, 0) + 1, step) if w > tile else [0]
    ys, xs = list(ys), list(xs)
    if h > tile and ys[-1] + tile < h:
        ys.append(h - tile)
    if w > tile and xs[-1] + tile < w:
        xs.append(w - tile)
    for y in ys:
        for x in xs:
            sub = arr[y:y + tile, x:x + tile]
            det.setInputSize((sub.shape[1], sub.shape[0]))
            _, faces = det.detect(sub)
            for f in faces if faces is not None else []:
                fx, fy, fw, fh = (int(v) for v in f[:4])
                boxes.append((x + fx, y + fy, x + fx + fw, y + fy + fh))
    return _merge(boxes)


def _merge(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for b in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if not any(_iou(b, o) > 0.3 for o in out):
            out.append(b)
    return out


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def blur_boxes(im: Image.Image, boxes: list[tuple[int, int, int, int]], pad: float = 0.25) -> Image.Image:
    """Irreversible blur: pixelate, then Gaussian, over each (padded) box."""
    out = im.copy()
    for x0, y0, x1, y1 in boxes:
        pw, ph = int((x1 - x0) * pad), int((y1 - y0) * pad)
        bx = (max(0, x0 - pw), max(0, y0 - ph), min(im.width, x1 + pw), min(im.height, y1 + ph))
        if bx[2] - bx[0] < 2 or bx[3] - bx[1] < 2:
            continue
        region = out.crop(bx)
        small = region.resize((max(1, region.width // 12), max(1, region.height // 12)), Image.Resampling.BILINEAR)
        region = small.resize(region.size, Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(max(2, region.width // 10)))
        out.paste(region, bx)
    return out


def enhance(im: Image.Image, mode: str = "text") -> Image.Image:
    """mode: text (sharp, high local contrast) | lowlight (lift shadows) | denoise."""
    if mode == "denoise":
        return im.filter(ImageFilter.MedianFilter(3))
    if mode == "lowlight":
        arr = np.asarray(im).astype(np.float32) / 255.0
        arr = np.power(arr, 0.6)  # gamma lift
        return ImageOps.autocontrast(Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8)), cutoff=1)
    # text: local histogram equalisation on luminance (CLAHE), then unsharp mask
    import cv2
    ycc = np.asarray(im.convert("YCbCr")).copy()
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    ycc[:, :, 0] = clahe.apply(ycc[:, :, 0])
    out = Image.fromarray(ycc, "YCbCr").convert("RGB")
    return out.filter(ImageFilter.UnsharpMask(radius=2, percent=160, threshold=2))


@dataclass
class PrivacyResult:
    image: Image.Image
    faces_blurred: int
    regions_blurred: int
    metadata_removed: list[str] = field(default_factory=list)


def privacy_clean(im: Image.Image, metadata_fields: list[str], regions: list[tuple[float, float, float, float]] | None = None,
                  blur_faces: bool = True) -> PrivacyResult:
    boxes = detect_faces(im) if blur_faces else []
    manual = [norm_box(*r, im.width, im.height) for r in (regions or [])]
    out = blur_boxes(im, boxes)
    out = blur_boxes(out, manual, pad=0.0)
    # rebuilding from raw pixels guarantees no EXIF/XMP/ICC/MakerNote survives
    clean = Image.frombytes("RGB", out.size, out.convert("RGB").tobytes())
    return PrivacyResult(clean, len(boxes), len(manual), metadata_fields)


def select(im: Image.Image, x0: float, y0: float, x1: float, y1: float, max_side: int = 1024,
           max_zoom: float = 4.0) -> tuple[Image.Image, tuple[int, int, int, int]]:
    box = norm_box(x0, y0, x1, y1, im.width, im.height)
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        raise ValueError("selection too small (< 8 px)")
    crop = im.crop(box)
    k = min(max_side / max(crop.size), max_zoom)
    if k != 1:
        crop = crop.resize((max(1, round(crop.width * k)), max(1, round(crop.height * k))), Image.Resampling.LANCZOS)
    return crop, box


def save_export(result: PrivacyResult, path: str | Path | IO[bytes], raw_gps_ifd: dict | None = None, keep_gps: bool = False,
                quality: int = 92) -> bool:
    """Write a privacy-cleaned image. Only GPS is ever re-attached, and only on request."""
    if keep_gps and raw_gps_ifd:
        exif = Image.Exif()
        exif[0x8825] = raw_gps_ifd
        result.image.save(path, "JPEG", quality=quality, exif=exif)
        return True
    result.image.save(path, "JPEG", quality=quality)
    return False

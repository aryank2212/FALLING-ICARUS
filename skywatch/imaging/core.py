"""Loading, metadata and encoding.

Images are untrusted input: Pillow's decompression-bomb guard stays on, and
we cap pixel counts before doing anything else.
"""

from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, ImageOps

MAX_PIXELS = 60_000_000          # reject absurd inputs outright
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
MODEL_MAX_SIDE = 1600            # longest side sent to a vision model


@dataclass
class Metadata:
    width: int
    height: int
    format: str
    sha256: str
    fields: dict[str, Any] = field(default_factory=dict)
    gps: dict[str, Any] | None = None   # decoded lat/lon/alt/direction/time if present
    raw_gps_ifd: dict[int, Any] | None = None  # original GPS IFD, only re-attached if the user opts to keep GPS

    @property
    def has_gps(self) -> bool:
        return bool(self.gps and "lat" in self.gps and "lon" in self.gps)


_TAGS = {v: k for k, v in ExifTags.TAGS.items()}
_KEEP = ["Make", "Model", "Software", "DateTime", "DateTimeOriginal", "OffsetTimeOriginal", "LensModel",
         "FocalLength", "FocalLengthIn35mmFilm", "ExposureTime", "FNumber", "ISOSpeedRatings", "Orientation"]


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError, ZeroDivisionError):
        return float("nan")


def _dms(v: Any, ref: str) -> float | None:
    try:
        d = _f(v[0]) + _f(v[1]) / 60 + _f(v[2]) / 3600
    except (TypeError, IndexError):
        return None
    return -d if ref in ("S", "W") else d


def load(path: str | Path) -> tuple[Image.Image, Metadata]:
    raw = Path(path).read_bytes()
    im: Image.Image = Image.open(io.BytesIO(raw))
    if im.width * im.height > MAX_PIXELS:
        raise ValueError("image too large")
    exif = im.getexif()
    fields: dict[str, Any] = {}
    for name in _KEEP:
        tag = _TAGS.get(name)
        val = exif.get(tag) if tag is not None else None
        if val is None and tag is not None:
            val = exif.get_ifd(0x8769).get(tag)
        if val is not None:
            fields[name] = str(val)[:120]
    gps = None
    g = exif.get_ifd(0x8825)
    if g:
        lat, lon = _dms(g.get(2), g.get(1, "N")), _dms(g.get(4), g.get(3, "E"))
        hms = g.get(7)
        gps = {k: v for k, v in {
            "lat": round(lat, 6) if lat is not None else None, "lon": round(lon, 6) if lon is not None else None,
            "alt_m": round(_f(g.get(6)), 1) if g.get(6) is not None else None,
            "img_direction_deg": round(_f(g.get(17)), 1) if g.get(17) is not None else None,
            "date_utc": g.get(29), "time_utc": ":".join(str(int(_f(x))) for x in hms) if hms else None,
        }.items() if v is not None}
    fmt = im.format or "unknown"
    im = ImageOps.exif_transpose(im).convert("RGB")
    return im, Metadata(im.width, im.height, fmt, hashlib.sha256(raw).hexdigest(), fields, gps, dict(g) if g else None)


def fit(im: Image.Image, max_side: int = MODEL_MAX_SIDE) -> Image.Image:
    s = max(im.size)
    if s <= max_side:
        return im
    k = max_side / s
    return im.resize((round(im.width * k), round(im.height * k)), Image.Resampling.LANCZOS)


def to_jpeg_b64(im: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)  # no exif argument: nothing carried over
    return base64.b64encode(buf.getvalue()).decode()


def norm_box(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> tuple[int, int, int, int]:
    """Normalised [0,1] box -> pixel box, clamped and ordered."""
    xs = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
    ys = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
    return round(xs[0] * w), round(ys[0] * h), round(xs[1] * w), round(ys[1] * h)

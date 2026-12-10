"""Image forensics HINTS. None of these prove manipulation; all need expert reading.

* JPEG quality: estimated from the luminance quantisation table against the standard
  IJG table; non-standard tables point to a specific encoder (camera, phone, editor).
* Error level analysis (ELA): recompress below the file's quality and measure the difference.
  Regions with a different compression history stand out, but so do sharp, in-focus detail,
  edges and text. A region is reported only when it is one compact cluster covering a minority
  of the frame ("localized"); detail-driven patterns are reported as "diffuse".
* Noise residual consistency: camera sensor noise is roughly uniform across a frame;
  pasted regions often have different noise. Outlier blocks are flagged.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from ..imaging.core import load

# Standard IJG luminance quantisation table (quality 50), natural (row-major) order.
IJG_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=float)


def ijg_table(q: int) -> np.ndarray:
    scale = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((IJG_LUMA * scale + 50) / 100), 1, 255)


@dataclass
class Forensics:
    format: str
    jpeg_quality_estimate: int | None = None
    jpeg_tables_standard: bool | None = None
    jpeg_table_mismatch: float | None = None
    ela: dict[str, Any] = field(default_factory=dict)
    noise: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=lambda: [
        "These are hints, not proof. Recompression by platforms, resizing, text and sharp edges all produce false alarms.",
        "Compare suspicious regions with the image content before drawing conclusions."])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def jpeg_quality(path: str | Path) -> tuple[int | None, bool | None, float | None]:
    with Image.open(path) as im:
        q = getattr(im, "quantization", None)
        if not q or im.format != "JPEG":
            return None, None, None
        table = np.array(q[0], dtype=float)
    if table.size != 64:
        return None, None, None
    # Pillow returns the table in natural order; compare with each standard quality's table.
    errs = {qq: float(np.mean(np.abs(ijg_table(qq) - table))) for qq in range(1, 101)}
    best = min(errs, key=errs.__getitem__)
    return best, errs[best] < 0.5, round(errs[best], 3)


def _fit_block(a: np.ndarray, size: int) -> int:
    """Shrink the block for images smaller than one block (thumbnails), never below 1 px."""
    return max(1, min(size, a.shape[0], a.shape[1]))


def _blocks(a: np.ndarray, size: int) -> np.ndarray:
    size = _fit_block(a, size)
    h, w = (a.shape[0] // size) * size, (a.shape[1] // size) * size
    return a[:h, :w].reshape(h // size, size, w // size, size).mean(axis=(1, 3))


def _heat(blockmap: np.ndarray, size: tuple[int, int]) -> Image.Image:
    v = blockmap / (np.percentile(blockmap, 99) + 1e-9)
    rgb = np.stack([np.clip(v * 255, 0, 255), np.clip(v * 120, 0, 255), np.clip((1 - v) * 90, 0, 255)], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb).resize(size, Image.Resampling.NEAREST)


def _outliers(blockmap: np.ndarray, k: float = 3.5) -> tuple[float, np.ndarray]:
    med = np.median(blockmap)
    mad = np.median(np.abs(blockmap - med)) * 1.4826 + 1e-9
    z = (blockmap - med) / mad
    return float((z > k).mean()), z


def _components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """8-connected components of a boolean block grid, largest first."""
    seen = np.zeros_like(mask, dtype=bool)
    comps: list[list[tuple[int, int]]] = []
    h, w = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack, cells = [(int(y), int(x))], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            cells.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        comps.append(cells)
    return sorted(comps, key=len, reverse=True)


# A splice shows up as ONE compact cluster covering a minority of the frame. Thresholds sit mid-gap
# between measured cases: synthetic splices (cluster 11-16% of frame, dominance 1.0, fill >= 0.69)
# vs untouched content (sharp detail over bokeh: cluster 36-41% of frame; broken lattice of sharp
# detail: dominance 0.58; global colour edit: dominance 0.26, fill 0.12).
# Known limit: ONE sharp object on a blurred background is indistinguishable from a splice by ELA.
MAX_CLUSTER_FRACTION = 0.30
MIN_DOMINANCE = 0.8
MIN_FILL = 0.25


def ela(im: Image.Image, quality: int = 90, block: int = 16) -> tuple[dict[str, Any], Image.Image]:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    re = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    diff = np.abs(np.asarray(im, dtype=float) - np.asarray(re, dtype=float)).mean(axis=2)
    block = _fit_block(diff, block)
    bm = _blocks(diff, block)
    frac, z = _outliers(bm)
    hot = z > 3.5
    comps = _components(hot)
    pattern, bbox, cluster = "none", None, None
    if comps:
        big = comps[0]
        ys, xs = [c[0] for c in big], [c[1] for c in big]
        box_blocks = (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)
        cluster = {"blocks": len(big), "frame_fraction": round(len(big) / hot.size, 4),
                   "dominance": round(len(big) / int(hot.sum()), 3), "fill": round(len(big) / box_blocks, 3)}
        if (len(big) >= 4 and cluster["frame_fraction"] <= MAX_CLUSTER_FRACTION
                and cluster["dominance"] >= MIN_DOMINANCE and cluster["fill"] >= MIN_FILL):
            pattern = "localized"
            bbox = [round(min(xs) / bm.shape[1], 3), round(min(ys) / bm.shape[0], 3),
                    round((max(xs) + 1) / bm.shape[1], 3), round((max(ys) + 1) / bm.shape[0], 3)]
        elif hot.mean() > 0.02:
            pattern = "diffuse"
    meaning = {"localized": "one compact region compresses differently from the rest: either a pasted region or simply "
                            "the sharpest, most detailed object in the frame. Compare the region with the photo.",
               "diffuse": "error follows image detail and edges across the frame: typical of untouched photos",
               "none": "no notable error-level anomalies"}[pattern]
    return ({"resave_quality": quality, "mean_error": round(float(diff.mean()), 3), "p99_error": round(float(np.percentile(diff, 99)), 3),
             "outlier_block_fraction": round(frac, 4), "pattern": pattern, "meaning": meaning,
             "largest_cluster": cluster, "outlier_bbox_norm": bbox}, _heat(bm, im.size))


def noise_map(im: Image.Image, block: int = 32) -> tuple[dict[str, Any], Image.Image]:
    g = im.convert("L")
    resid = np.abs(np.asarray(g, dtype=float) - np.asarray(g.filter(ImageFilter.MedianFilter(3)), dtype=float))
    block = _fit_block(resid, block)
    bm = _blocks(resid, block)
    frac, _ = _outliers(bm)
    return ({"block": block, "median_residual": round(float(np.median(bm)), 3), "outlier_block_fraction": round(frac, 4)},
            _heat(bm, im.size))


def analyze_forensics(path: str | Path, out_dir: str | Path | None = None) -> Forensics:
    path = Path(path)
    im, md = load(path)
    f = Forensics(md.format.lower())
    if md.format == "JPEG":
        f.jpeg_quality_estimate, f.jpeg_tables_standard, f.jpeg_table_mismatch = jpeg_quality(path)
        if f.jpeg_tables_standard is False:
            f.caveats.append("Non-standard quantisation tables: the quality number is approximate and the file "
                             "came from a specific encoder (camera, phone, editor), not a generic library.")
    else:
        f.caveats.append("ELA is most meaningful on JPEGs; on lossless formats it mostly reflects image content.")
    small = im if max(im.size) <= 2048 else im.resize((round(im.width * 2048 / max(im.size)), round(im.height * 2048 / max(im.size))))
    # Resave BELOW the file's quality: at the same quality recompression is nearly idempotent and
    # shows no contrast (measured: inside/outside ratio 1.05 at q95 vs 2.65 at q90 on a q95 splice).
    est = f.jpeg_quality_estimate
    f.ela, ela_img = ela(small, quality=90 if est is None or est > 90 else max(est - 10, 40))
    f.noise, noise_img = noise_map(small)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, img in (("ela", ela_img), ("noise", noise_img)):
            p = out / f"{path.stem}.{name}.png"
            img.save(p)
            f.artifacts[name] = str(p)
    return f

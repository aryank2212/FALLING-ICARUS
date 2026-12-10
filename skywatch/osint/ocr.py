"""Scene-text OCR with Tesseract: signs, shop fronts, captions burned into images (#57).

Runs locally (the ``tesseract`` binary, no network, no model download at run time). Photos are
not documents, so this does more than one plain pass:

1. **Script detection** (Tesseract OSD) picks the language models to try: Cyrillic -> Russian +
   Ukrainian, Devanagari -> Hindi, Han -> Chinese, and so on. Latin script is always tried.
2. **Two image variants** (contrast-stretched greyscale, and an upscaled sharpened copy for small
   text) with sparse-text page segmentation, which suits scattered signs better than page layout.
3. **Merge and filter**: lines are kept when Tesseract's confidence and the share of real letters
   are high enough, then de-duplicated across passes. Boxes are normalised to the original image.

Language models live in ``data/tessdata`` (or ``$SKYWATCH_TESSDATA``); without them only the
system languages (usually English) are read, and other scripts are only *detected*.
OCR on photos misses stylised, angled and small text. An empty result means "nothing read",
never "no text in the image".
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps

DEFAULT_TESSDATA = Path("data/tessdata")
MIN_LINE_CONF = 55.0
MAX_SIDE = 2400

# Tesseract OSD script name -> traineddata files to try (only those installed are used)
SCRIPT_LANGS: dict[str, list[str]] = {
    "Latin": ["deu", "fra", "eng", "vie"],  # deu+fra first keeps diacritics (ä, ß, é); eng reads the rest
    "Cyrillic": ["rus", "ukr"],
    "Arabic": ["ara", "fas", "urd"],
    "Devanagari": ["hin", "mar", "nep"],
    "Han": ["chi_sim", "chi_tra"],
    "Japanese": ["jpn"],
    "Katakana": ["jpn"],
    "Hiragana": ["jpn"],
    "Hangul": ["kor"],
    "Thai": ["tha"],
    "Greek": ["ell"],
    "Hebrew": ["heb"],
    "Bengali": ["ben"],
    "Tamil": ["tam"],
    "Telugu": ["tel"],
    "Gujarati": ["guj"],
    "Gurmukhi": ["pan"],
    "Kannada": ["kan"],
    "Malayalam": ["mal"],
}
NO_SPACE_SCRIPTS = {"Han", "Japanese", "Katakana", "Hiragana", "Thai"}


@dataclass
class OcrLine:
    text: str
    conf: float
    box: list[float]          # normalised x0, y0, x1, y1 on the original image
    langs: str
    variant: str


@dataclass
class OcrResult:
    lines: list[OcrLine] = field(default_factory=list)
    osd: dict[str, Any] = field(default_factory=dict)
    langs_available: list[str] = field(default_factory=list)
    langs_used: list[str] = field(default_factory=list)
    engine: str = ""
    elapsed_s: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["text"] = self.text
        return d


def tessdata_dir() -> Path | None:
    p = Path(os.environ.get("SKYWATCH_TESSDATA", str(DEFAULT_TESSDATA)))
    return p if (p / "eng.traineddata").exists() else None


def available() -> bool:
    return shutil.which("tesseract") is not None


def _base_cmd() -> list[str]:
    cmd = ["tesseract"]
    td = tessdata_dir()
    if td is not None:
        cmd += ["--tessdata-dir", str(td)]
    return cmd


def _run(args: list[str], timeout: float = 40.0) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}  # passes run in parallel; one thread each
    return subprocess.run(_base_cmd() + args, capture_output=True, text=True, timeout=timeout, env=env, check=False)


def list_langs() -> list[str]:
    if not available():
        return []
    r = _run(["--list-langs"], 15)
    return sorted({ln.strip() for ln in (r.stdout + r.stderr).splitlines()[1:] if re.fullmatch(r"[a-z_]{3,12}", ln.strip())})


def version() -> str:
    if not available():
        return ""
    r = _run(["--version"], 15)
    m = re.search(r"tesseract\s+v?([\d.]+)", r.stdout + r.stderr)
    return f"tesseract {m.group(1)}" if m else "tesseract"


def detect_script(png: Path) -> dict[str, Any]:
    """Tesseract OSD: script and orientation. Needs a fair amount of text; fails quietly otherwise."""
    r = _run([str(png), "-", "--psm", "0", "-l", "osd"], 30)
    out = r.stdout + r.stderr
    d: dict[str, Any] = {}
    for key, pat in (("orientation_deg", r"Orientation in degrees:\s*(\d+)"), ("rotate_deg", r"Rotate:\s*(\d+)"),
                     ("script", r"Script:\s*([A-Za-z_]+)"), ("script_conf", r"Script confidence:\s*([\d.]+)"),
                     ("orientation_conf", r"Orientation confidence:\s*([\d.]+)")):
        m = re.search(pat, out)
        if m:
            d[key] = float(m.group(1)) if key != "script" else m.group(1)
    if not d:
        d["error"] = "too little text for script detection"
    return d


def _variants(im: Image.Image) -> dict[str, Image.Image]:
    g = ImageOps.autocontrast(ImageOps.grayscale(im), cutoff=1)
    s = max(g.size)
    if s > MAX_SIDE:
        k = MAX_SIDE / s
        g = g.resize((round(g.width * k), round(g.height * k)), Image.Resampling.LANCZOS)
    up = g
    if max(g.size) < 1600:  # small text gains most from upscaling
        up = g.resize((g.width * 2, g.height * 2), Image.Resampling.LANCZOS)
    up = up.filter(ImageFilter.UnsharpMask(radius=2, percent=160, threshold=2))
    return {"contrast": g, "sharp": up}


def _is_letter(ch: str) -> bool:
    # combining marks (Devanagari vowel signs, Thai tone marks...) are part of words, not noise
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def _alnum_share(s: str) -> float:
    letters = sum(_is_letter(ch) for ch in s)
    return letters / max(1, len(s.replace(" ", "")))


# OSD script name -> Unicode character-name prefixes
_UNI = {"Latin": ("LATIN", "DIGIT"), "Cyrillic": ("CYRILLIC",), "Arabic": ("ARABIC",), "Devanagari": ("DEVANAGARI",),
        "Han": ("CJK",), "Japanese": ("HIRAGANA", "KATAKANA", "CJK"), "Hangul": ("HANGUL",), "Thai": ("THAI",),
        "Greek": ("GREEK",), "Hebrew": ("HEBREW",), "Bengali": ("BENGALI",), "Tamil": ("TAMIL",), "Telugu": ("TELUGU",),
        "Gujarati": ("GUJARATI",), "Gurmukhi": ("GURMUKHI",), "Kannada": ("KANNADA",), "Malayalam": ("MALAYALAM",)}


def script_share(text: str, script: str) -> float:
    """Share of letters in ``text`` that belong to ``script`` (combining marks count with their base)."""
    pref = _UNI.get(script)
    if not pref:
        return 0.0
    n = hit = 0
    for ch in text:
        if not _is_letter(ch):
            continue
        n += 1
        if unicodedata.name(ch, "").startswith(pref):
            hit += 1
    return hit / n if n else 0.0


def _junk(text: str) -> bool:
    t = text.strip()
    if sum(_is_letter(ch) for ch in t) < 2 or _alnum_share(t) < 0.6:
        return True
    if re.fullmatch(r"(.)\1{2,}", t.replace(" ", "")):
        return True
    # isolated Latin fragments like "ll", "Il", "|" from texture are noise; keep CJK singles
    return bool(len(t) <= 2 and t.isascii())


def _parse_tsv(tsv: str, size: tuple[int, int], langs: str, variant: str, script: str | None) -> list[OcrLine]:
    w, h = size
    groups: dict[tuple[str, str, str], list[tuple[str, float, int, int, int, int]]] = {}
    for row in tsv.splitlines()[1:]:
        c = row.split("\t")
        if len(c) < 12 or c[0] != "5":
            continue
        txt = c[11].strip()
        try:
            conf = float(c[10])
        except ValueError:
            continue
        if not txt or conf < 0:
            continue
        x, y, bw, bh = (int(c[6]), int(c[7]), int(c[8]), int(c[9]))
        groups.setdefault((c[2], c[3], c[4]), []).append((txt, conf, x, y, bw, bh))
    out = []
    joiner = "" if script in NO_SPACE_SCRIPTS else " "
    for words in groups.values():
        text = unicodedata.normalize("NFC", joiner.join(wd[0] for wd in words)).strip()
        conf = sum(wd[1] for wd in words) / len(words)
        if conf < MIN_LINE_CONF or _junk(text):
            continue
        x0 = min(wd[2] for wd in words)
        y0 = min(wd[3] for wd in words)
        x1 = max(wd[2] + wd[4] for wd in words)
        y1 = max(wd[3] + wd[5] for wd in words)
        out.append(OcrLine(text[:200], round(conf, 1), [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
                           langs, variant))
    return out


def _pass(png: Path, size: tuple[int, int], langs: str, variant: str, psm: int, script: str) -> list[OcrLine]:
    # -c instead of the "tsv" config file: a custom --tessdata-dir has no configs/ folder
    r = _run([str(png), "-", "--psm", str(psm), "-l", langs, "-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0"], 60)
    lines = _parse_tsv(r.stdout, size, langs, variant, script)
    # a model for one script reads other scripts as garbage: keep only lines in its own script
    return [ln for ln in lines if script_share(ln.text, script) >= 0.6]


def _norm(s: str) -> str:
    return "".join(ch for ch in s.casefold() if _is_letter(ch))


def _overlap(a: list[float], b: list[float]) -> float:
    """Intersection over the smaller box."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / small if small > 0 else 0.0


def _script_sets(installed: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for script, names in SCRIPT_LANGS.items():
        have = [n for n in names if n in installed]
        if script == "Latin":
            have = have[:3]
        if have and "+".join(have) not in out.values():
            out[script] = "+".join(have)
    return out


# ---------------------------------------------------------------- scene-text regions
# Tesseract reads clean text lines well but cannot find text in a street photo by itself (brick walls,
# sign frames, poles). Classic scene-text detection fixes that without any model: the morphological
# gradient marks strokes, a horizontal closing joins letters into line candidates, and each candidate is
# tightened to its character blobs (dropping sign frames) before Tesseract reads it as one line at ~48-64
# px text height, binarised. On a Berlin street-sign photo this turns "nothing read" into both names.
def text_regions(gray: Any, max_regions: int = 30) -> list[tuple[int, int, int, int]]:
    import cv2
    H, W = gray.shape
    k = 1600 / max(H, W) if max(H, W) > 1600 else 1.0
    small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else gray
    h, w = small.shape
    grad = cv2.morphologyEx(small, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    boxes: set[tuple[int, int, int, int]] = set()
    for kw in (max(7, w // 130), max(11, w // 70)):
        con = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
        for c in cv2.findContours(con, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, bw_, bh = cv2.boundingRect(c)
            if bh < 10 or bw_ < 24 or bh > h * 0.3 or not 1.2 <= bw_ / bh <= 30:
                continue
            fill = cv2.countNonZero(bw[y:y + bh, x:x + bw_]) / float(bw_ * bh)
            if 0.06 <= fill <= 0.9:
                boxes.add((int(x / k), int(y / k), int((x + bw_) / k), int((y + bh) / k)))
    return sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:max_regions]


def text_lines_in(crop: Any) -> list[tuple[int, int, int, int]]:
    """Character blobs in a region, grouped into lines; frames and specks are dropped."""
    import cv2
    _, t = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if t.mean() > 127:
        t = 255 - t                     # text as foreground
    h, w = t.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
    chars = []
    for i in range(1, n):
        x, y, cw, ch, area = (int(v) for v in stats[i])
        if area < 12 or ch < 0.2 * h or ch > 0.95 * h or cw > 0.6 * w or x == 0 or y == 0 or x + cw >= w or y + ch >= h:
            continue
        if ch > 6 * cw and ch > 0.4 * h or cw > 6 * ch:   # thin bars: sign frames, poles, underlines
            continue
        chars.append((x, y, x + cw, y + ch))
    lines: list[list[tuple[int, int, int, int]]] = []
    for c in sorted(chars, key=lambda c: (c[1] + c[3]) / 2):
        for ln in lines:
            ly0, ly1 = min(b[1] for b in ln), max(b[3] for b in ln)
            if min(ly1, c[3]) - max(ly0, c[1]) > 0.5 * (c[3] - c[1]):
                ln.append(c)
                break
        else:
            lines.append([c])
    out = []
    for ln in lines:
        hs = sorted(b[3] - b[1] for b in ln)
        med = hs[len(hs) // 2] if hs else 0
        ln = [b for b in ln if 0.45 * med <= b[3] - b[1] <= 1.8 * med]   # letters of one line have similar heights
        if len(ln) < 2:
            continue
        x0, y0 = min(b[0] for b in ln), min(b[1] for b in ln)
        x1, y1 = max(b[2] for b in ln), max(b[3] for b in ln)
        m = max(2, int(0.12 * (y1 - y0)))
        out.append((max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)))
    return out


def region_pass(im: Image.Image, sets: list[tuple[str, str]], td: Path, ex: ThreadPoolExecutor) -> list[list[OcrLine]]:
    import cv2
    import numpy as np
    gray = np.array(ImageOps.grayscale(im))
    H, W = gray.shape
    jobs: list[tuple[Path, tuple[float, float, float, float], str, str]] = []
    seen: set[tuple[int, int, int, int]] = set()
    n = 0
    for (x0, y0, x1, y1) in text_regions(gray):
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        for (lx0, ly0, lx1, ly1) in text_lines_in(crop):
            box = (x0 + lx0, y0 + ly0, x0 + lx1, y0 + ly1)
            key = (round(box[0] / 8), round(box[1] / 8), round(box[2] / 8), round(box[3] / 8))
            if key in seen or box[3] - box[1] < 8:
                continue
            seen.add(key)
            line = gray[box[1]:box[3], box[0]:box[2]]
            _, t = cv2.threshold(line, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            if t.mean() < 127:
                t = 255 - t                # dark text on white
            for hgt in (48, 64):
                s = hgt / max(1, t.shape[0])
                u = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
                u = cv2.copyMakeBorder(u, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
                p = td / f"line_{n}_{hgt}.png"
                cv2.imwrite(str(p), u)
                norm = (box[0] / W, box[1] / H, box[2] / W, box[3] / H)
                for script, ls in sets:
                    jobs.append((p, norm, script, ls))
            n += 1
            if n >= 40:
                break
        if n >= 40:
            break

    def read(j: tuple[Path, tuple[float, float, float, float], str, str]) -> OcrLine | None:
        p, norm, script, ls = j
        r = _run([str(p), "-", "--psm", "7", "-l", ls, "-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0"], 30)
        words = []
        for row in r.stdout.splitlines()[1:]:
            c = row.split("\t")
            if len(c) >= 12 and c[0] == "5" and c[11].strip():
                try:
                    words.append((c[11].strip(), float(c[10])))
                except ValueError:
                    continue
        if not words:
            return None
        text = unicodedata.normalize("NFC", ("" if script in NO_SPACE_SCRIPTS else " ").join(w for w, _ in words))
        conf = sum(cf for _, cf in words) / len(words)
        if conf < MIN_LINE_CONF + 5 or _junk(text) or script_share(text, script) < 0.6:
            return None
        return OcrLine(text[:200], round(conf, 1), [round(v, 4) for v in norm], ls, "region")

    best: dict[tuple[float, ...], OcrLine] = {}
    for ln in ex.map(read, jobs):
        if ln is not None:
            k = tuple(ln.box)
            if k not in best or ln.conf > best[k].conf:
                best[k] = ln
    return [list(best.values())]


def ocr_image(im: Image.Image, langs: list[str] | None = None, psm: int | None = None, max_workers: int = 8) -> OcrResult:
    """OCR a PIL image. ``langs`` overrides automatic script selection (traineddata names, e.g. ["hin"]).

    Automatic mode: Latin is always read; Tesseract OSD names the dominant script, and every other
    installed script is probed once (signs are often bilingual, e.g. Hindi + English), keeping only
    confident lines that are actually written in that script."""
    t0 = time.time()
    res = OcrResult()
    if not available():
        res.warnings.append("tesseract is not installed: OCR skipped")
        return res
    res.langs_available = list_langs()
    res.engine = version()
    im = ImageOps.exif_transpose(im).convert("RGB")
    sets = _script_sets(res.langs_available)
    with tempfile.TemporaryDirectory(prefix="skyocr-") as td:
        paths: dict[str, tuple[Path, tuple[int, int]]] = {}
        for name, v in _variants(im).items():
            p = Path(td) / f"{name}.png"
            v.save(p)
            paths[name] = (p, v.size)
        modes = [("contrast", psm or 3), ("sharp", psm or 11)]
        jobs: list[tuple[str, str, str, int]] = []      # script, langs, variant, psm
        probes: list[tuple[str, str, str, int]] = []
        if langs:
            chosen = "+".join(x for x in langs if x in res.langs_available) or "eng"
            script = next((s for s, ls in SCRIPT_LANGS.items() if chosen.split("+")[0] in ls), "Latin")
            jobs = [(script, chosen, v, m) for v, m in modes]
        else:
            res.osd = detect_script(paths["contrast"][0])
            if "error" in res.osd:
                res.osd = detect_script(paths["sharp"][0]) or res.osd
            main = res.osd.get("script") if float(res.osd.get("script_conf", 0) or 0) >= 1.0 else None
            if main and main not in sets and main != "Latin":
                res.warnings.append(f"{main} script detected but no language model for it is installed")
            for script, ls in sets.items():
                if script in ("Latin", main):
                    jobs += [(script, ls, v, m) for v, m in modes]
                else:
                    probes.append((script, ls, "contrast", psm or 3))

        def run(j: tuple[str, str, str, int]) -> list[OcrLine]:
            script, ls, v, m = j
            return _pass(paths[v][0], paths[v][1], ls, v, m, script)

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(run, jobs + probes))
            # a probe that read confident text in its script gets the second variant too
            hit = [p for p, r in zip(probes, results[len(jobs):]) if any(ln.conf >= 70 for ln in r)]
            results = results[:len(jobs)] + [[ln for ln in r if ln.conf >= 70] for r in results[len(jobs):]]
            results += list(ex.map(run, [(s, ls, "sharp", psm or 11) for s, ls, _, _ in hit]))
            if psm is None:   # full images only: scene text needs line regions (a region crop is already one block)
                region_sets = sorted({(j[0], j[1]) for j in jobs} | {(h[0], h[1]) for h in hit})
                results += region_pass(im, region_sets, Path(td), ex)
        res.langs_used = sorted({j[1] for j in jobs} | {h[1] for h in hit})
    best: dict[str, OcrLine] = {}
    for lines in results:
        for ln in lines:
            k = _norm(ln.text)
            if len(k) >= 2 and (k not in best or ln.conf > best[k].conf):
                best[k] = ln
    # Overlapping readings of the same spot (two passes, or a wrong-script model reading Latin as
    # Thai): keep the more confident one, unless the other is a clearly longer reading of the line.
    final: list[OcrLine] = []
    for ln in sorted(best.values(), key=lambda ln: -ln.conf):
        clash = next((i for i, o in enumerate(final) if _overlap(ln.box, o.box) > 0.5), None)
        if clash is None:
            final.append(ln)
        else:
            longer = len(_norm(ln.text)) / max(1, len(_norm(final[clash].text)))
            # a full reading beats a confident fragment of the same spot ("Mehringdamm" over "ehr")
            if longer >= 2.0 and ln.conf >= 70 or longer > 1.5 and ln.conf >= final[clash].conf - 5:
                final[clash] = ln
    final.sort(key=lambda ln: (ln.box[1], ln.box[0]))
    res.lines = final[:120]
    res.elapsed_s = round(time.time() - t0, 2)
    return res


def ocr_file(path: str | Path, langs: list[str] | None = None) -> OcrResult:
    with Image.open(path) as im:
        im.load()
        return ocr_image(im, langs)


def ocr_region(im: Image.Image, box: tuple[float, float, float, float], langs: list[str] | None = None) -> OcrResult:
    """OCR one region (normalised box), upscaled, as a single text block: for reading one sign."""
    w, h = im.size
    x0, y0, x1, y1 = (max(0.0, min(1.0, v)) for v in box)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    crop = im.crop((round(x0 * w), round(y0 * h), max(round(x1 * w), round(x0 * w) + 1), max(round(y1 * h), round(y0 * h) + 1)))
    k = max(1.0, 900 / max(crop.size))
    if k > 1:
        crop = crop.resize((round(crop.width * k), round(crop.height * k)), Image.Resampling.LANCZOS)
    r = ocr_image(crop, langs, psm=6)
    for ln in r.lines:  # map the boxes back to the full image
        bx0, by0, bx1, by1 = ln.box
        ln.box = [round(x0 + bx0 * (x1 - x0), 4), round(y0 + by0 * (y1 - y0), 4),
                  round(x0 + bx1 * (x1 - x0), 4), round(y0 + by1 * (y1 - y0), 4)]
    return r

"""Video verification: container metadata and keyframes (#57). Needs ffmpeg/ffprobe; local only.

* **metadata** (ffprobe): creation time, the recording device's location (QuickTime ISO 6709
  ``location`` tags written by iPhones and many Android phones), make/model/software, encoder,
  container brand (``qt`` = Apple QuickTime), duration, resolution, frame rate, rotation, audio.
* **keyframes**: the first frame plus scene changes (capped), saved as JPEGs. Each keyframe goes
  through the same image pipeline as photos (OCR, face blur before any model, reverse-search
  hand-off), which is how video claims are usually checked.

The location tag is personal data of whoever filmed: like EXIF GPS it is only used when the
scene is public (the case engine enforces that gate).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VIDEO_MAGIC = (b"ftyp", b"\x1aE\xdf\xa3", b"RIFF", b"OggS", b"\x00\x00\x01\xba")


def is_video(head: bytes) -> bool:
    return head[4:8] == b"ftyp" and head[8:12] not in (b"heic", b"heix", b"avif", b"mif1", b"msf1") or head[:4] in (b"\x1aE\xdf\xa3",) \
        or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")


@dataclass
class VideoReport:
    file: str
    duration_s: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    rotation: int | None = None
    codec: str | None = None
    has_audio: bool = False
    container: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    creation_time_utc: str | None = None
    local_time: str | None = None            # Apple creationdate keeps the local offset
    location: dict[str, float] | None = None
    device: dict[str, str] = field(default_factory=dict)
    keyframes: list[dict[str, Any]] = field(default_factory=list)
    findings: list[dict[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ISO6709 = re.compile(r"([+-]\d{1,2}(?:\.\d+)?)([+-]\d{1,3}(?:\.\d+)?)([+-]\d+(?:\.\d+)?)?")
KEEP_TAGS = {"creation_time", "location", "location-eng", "com.apple.quicktime.location.iso6709", "com.apple.quicktime.make",
             "com.apple.quicktime.model", "com.apple.quicktime.software", "com.apple.quicktime.creationdate", "encoder",
             "major_brand", "minor_version", "compatible_brands", "handler_name", "com.android.version",
             "com.android.manufacturer", "com.android.model", "make", "model", "date", "title", "comment",
             "com.apple.quicktime.location.accuracy.horizontal"}
PERSONAL_TAGS = {"artist", "author", "copyright", "com.apple.quicktime.author", "com.apple.quicktime.artist",
                 "com.apple.quicktime.displayname", "com.apple.quicktime.content.identifier"}


def available() -> bool:
    return shutil.which("ffprobe") is not None and shutil.which("ffmpeg") is not None


def _probe(path: Path) -> dict[str, Any]:
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                       capture_output=True, text=True, timeout=60, check=False)
    if r.returncode != 0:
        raise ValueError(f"ffprobe failed: {r.stderr.strip()[:200]}")
    return json.loads(r.stdout or "{}")


def analyze_video(path: str | Path, out_dir: str | Path | None = None, max_frames: int = 8, scene: float = 0.35) -> VideoReport:
    p = Path(path)
    rep = VideoReport(file=p.name)
    if not available():
        rep.errors.append("ffmpeg/ffprobe not installed: video analysis skipped")
        return rep
    try:
        d = _probe(p)
    except (ValueError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        rep.errors.append(str(e)[:200])
        return rep
    fmt = d.get("format", {})
    try:
        rep.duration_s = round(float(fmt.get("duration")), 2)
    except (TypeError, ValueError):
        pass
    tags: dict[str, str] = {}
    withheld = []
    for src in [fmt.get("tags", {})] + [s.get("tags", {}) for s in d.get("streams", [])]:
        for k, v in (src or {}).items():
            kl = k.lower()
            if kl in PERSONAL_TAGS:
                withheld.append(k)
            elif kl in KEEP_TAGS:
                tags.setdefault(kl, str(v)[:200])
    rep.tags = tags
    if withheld:
        rep.findings.append({"severity": "info", "detail": f"personal fields present but withheld: {', '.join(sorted(set(withheld)))}"})
    rep.container = {k: fmt.get(k) for k in ("format_name", "format_long_name", "bit_rate", "size") if fmt.get(k)}
    for s in d.get("streams", []):
        if s.get("codec_type") == "video" and rep.width is None:
            rep.width, rep.height, rep.codec = s.get("width"), s.get("height"), s.get("codec_name")
            fr = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1"
            try:
                a, b = (float(x) for x in fr.split("/"))
                rep.fps = round(a / b, 2) if b else None
            except ValueError:
                pass
            rot = (s.get("tags") or {}).get("rotate")
            for sd in s.get("side_data_list", []) or []:
                if "rotation" in sd:
                    rot = sd["rotation"]
            if rot is not None:
                try:
                    rep.rotation = int(float(rot))
                except ValueError:
                    pass
        if s.get("codec_type") == "audio":
            rep.has_audio = True
    ct = tags.get("creation_time")
    if ct:
        try:
            rep.creation_time_utc = dt.datetime.fromisoformat(ct.split(";")[0].replace("Z", "+00:00")).astimezone(dt.UTC).isoformat()
        except ValueError:
            pass
    if tags.get("com.apple.quicktime.creationdate"):
        rep.local_time = tags["com.apple.quicktime.creationdate"]
    loc = tags.get("com.apple.quicktime.location.iso6709") or tags.get("location") or tags.get("location-eng")
    if loc:
        m = ISO6709.match(loc.strip())
        if m:
            lat, lon = float(m[1]), float(m[2])
            if abs(lat) <= 90 and abs(lon) <= 180 and not (lat == 0 and lon == 0):
                rep.location = {"lat": lat, "lon": lon}
                if m[3]:
                    rep.location["alt_m"] = float(m[3])
                acc = tags.get("com.apple.quicktime.location.accuracy.horizontal")
                if acc:
                    try:
                        rep.location["accuracy_m"] = float(acc)
                    except ValueError:
                        pass
    rep.device = {k.split(".")[-1]: v for k, v in tags.items() if k.endswith(("make", "model", "software", "manufacturer"))}
    brand = tags.get("major_brand", "")
    if brand.strip() == "qt":
        rep.findings.append({"severity": "info", "detail": "QuickTime container (Apple devices and editors)"})
    enc = (tags.get("encoder") or "").lower()
    if any(k in enc for k in ("lavf", "handbrake", "premiere", "final cut", "davinci", "capcut", "inshot")):
        rep.findings.append({"severity": "low", "detail": f"re-encoded or edited with '{tags.get('encoder')}'"})
    if not ct and not loc and not rep.device:
        rep.findings.append({"severity": "info", "detail": "no recording metadata: typical of copies downloaded from social media"})
    if out_dir is not None:
        rep.keyframes = keyframes(p, Path(out_dir), max_frames, scene)
    return rep


def keyframes(path: Path, out_dir: Path, max_frames: int = 8, scene: float = 0.35) -> list[dict[str, Any]]:
    """First frame plus scene changes, as JPEGs (frame_00.jpg...). Returns [{file, t_s}]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()
    vf = f"select='eq(n\\,0)+gt(scene\\,{scene})',showinfo,scale='min(1600,iw)':-2"
    r = subprocess.run(["ffmpeg", "-v", "info", "-nostdin", "-i", str(path), "-vf", vf, "-fps_mode", "vfr", "-frames:v", str(max_frames),
                        "-q:v", "3", str(out_dir / "frame_%02d.jpg")], capture_output=True, text=True, timeout=180, check=False)
    times = [float(m) for m in re.findall(r"pts_time:([\d.]+)", r.stderr)]
    frames = sorted(out_dir.glob("frame_*.jpg"))
    if not frames:  # very short or unusual files: take one frame at 1 s
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", "1", "-i", str(path), "-frames:v", "1", "-q:v", "3",
                        str(out_dir / "frame_01.jpg")], capture_output=True, timeout=60, check=False)
        frames = sorted(out_dir.glob("frame_*.jpg"))
    return [{"file": str(f), "t_s": round(times[i], 2) if i < len(times) else None} for i, f in enumerate(frames)]

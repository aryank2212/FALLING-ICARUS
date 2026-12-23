"""Deep media metadata without external tools: EXIF, XMP, IPTC-IIM, embedded thumbnails, file names (#57).

What it adds over the basic loader (imaging/core.py):

* **time**: DateTimeOriginal + OffsetTimeOriginal -> UTC; GPS time (always UTC) -> the camera's UTC
  offset when no offset tag exists; modification vs capture time
* **place**: GPS (with accuracy, altitude, camera heading), and the location fields newsrooms fill in
  (IPTC City / Sub-location / Province / Country, XMP photoshop:City, Iptc4xmpExt:LocationShown)
* **edit history**: software tags, XMP xmpMM:History (each "saved by" step), DocumentID lineage
* **embedded thumbnail vs main image**: a thumbnail that no longer matches means the image was
  edited or re-framed after the camera wrote it
* **file name patterns** with timestamps (IMG_20240512_103000, PXL_..., WhatsApp IMG-...-WA0001,
  FB_IMG_<unix ms>, Screenshot_..., signal-..., photo_..._@...)

Privacy: personal fields (Artist, Copyright owner, XMP dc:creator, IPTC By-line, owner names and
camera/lens serial numbers) are reported as *present* but their values are withheld: a serial
number links every photo a person took. This verifies media, it does not profile people.
"""

from __future__ import annotations

import datetime as dt
import io
import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, ImageOps

PERSONAL = {"Artist", "Copyright", "XPAuthor", "OwnerName", "CameraOwnerName", "BodySerialNumber", "LensSerialNumber",
            "SerialNumber", "InternalSerialNumber", "ImageUniqueID", "XPComment", "UserComment", "HostComputer"}
GPS_TAGS = ExifTags.GPSTAGS
TAGS = ExifTags.TAGS


@dataclass
class MediaMetadata:
    file: str
    format: str = ""
    width: int = 0
    height: int = 0
    exif: dict[str, Any] = field(default_factory=dict)
    gps: dict[str, Any] = field(default_factory=dict)
    xmp: dict[str, Any] = field(default_factory=dict)
    iptc: dict[str, Any] = field(default_factory=dict)
    times: list[dict[str, Any]] = field(default_factory=list)        # every timestamp found, normalised
    utc_offset_minutes: int | None = None
    utc_offset_source: str | None = None
    device: dict[str, str] = field(default_factory=dict)
    software: list[str] = field(default_factory=list)
    edit_history: list[dict[str, str]] = field(default_factory=list)
    location_fields: dict[str, str] = field(default_factory=dict)  # IPTC/XMP place names
    thumbnail: dict[str, Any] = field(default_factory=dict)
    filename: dict[str, Any] = field(default_factory=dict)
    withheld: list[str] = field(default_factory=list)
    findings: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean(v: Any) -> Any:
    if isinstance(v, bytes):
        try:
            s = v.decode("utf-16-le" if v[1:2] == b"\x00" else "utf-8", errors="strict").strip("\x00 ")
        except UnicodeDecodeError:
            return f"<{len(v)} bytes>"
        return s[:200]
    if isinstance(v, tuple):
        return [_clean(x) for x in v][:16]
    if hasattr(v, "numerator") and hasattr(v, "denominator"):
        try:
            return round(float(v), 6)
        except (ZeroDivisionError, ValueError):
            return None
    if isinstance(v, str):
        return v.strip("\x00 ")[:200]
    return v


def _rat(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms(v: Any, ref: Any) -> float | None:
    try:
        d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    except (TypeError, IndexError, ValueError, ZeroDivisionError):
        return None
    return -d if str(ref).upper().startswith(("S", "W")) else d


def parse_exif_time(s: str | None, offset: str | None = None) -> dt.datetime | None:
    if not s:
        return None
    s = str(s).strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            t = dt.datetime.strptime(s[:19], fmt)
            break
        except ValueError:
            continue
    else:
        try:
            t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None
    if t.tzinfo is None and offset:
        m = re.fullmatch(r"\s*([+-])(\d{2}):?(\d{2})\s*", str(offset))
        if m:
            mins = int(m[2]) * 60 + int(m[3])
            t = t.replace(tzinfo=dt.timezone(dt.timedelta(minutes=mins if m[1] == "+" else -mins)))
    return t


def _exif(im: Image.Image, md: MediaMetadata) -> None:
    ex = im.getexif()
    if not ex:
        return
    flat: dict[str, Any] = {}
    for k, v in ex.items():
        flat[TAGS.get(k, f"0x{k:04x}")] = v
    for ifd in (0x8769, 0xA005):  # Exif, Interop
        try:
            for k, v in ex.get_ifd(ifd).items():
                flat.setdefault(TAGS.get(k, f"0x{k:04x}"), v)
        except (KeyError, ValueError):
            pass
    for name, v in flat.items():
        if name in ("MakerNote", "ExifOffset", "GPSInfo", "PrintImageMatching", "InteropOffset"):
            if name == "MakerNote":
                md.exif["MakerNote"] = f"present ({len(v) if isinstance(v, bytes) else '?'} bytes, not decoded)"
            continue
        if name in PERSONAL:
            md.withheld.append(f"EXIF {name}")
            continue
        cv = _clean(v)
        if cv not in (None, "", []):
            md.exif[name] = cv
    md.device = {k: str(md.exif[k]) for k in ("Make", "Model", "LensMake", "LensModel") if k in md.exif}
    if "Software" in md.exif:
        md.software.append(str(md.exif["Software"]))
    g = ex.get_ifd(0x8825)
    if g:
        lat = _dms(g.get(2), g.get(1, "N"))
        lon = _dms(g.get(4), g.get(3, "E"))
        gps: dict[str, Any] = {}
        if lat is not None and lon is not None and not (lat == 0 and lon == 0):
            gps["lat"], gps["lon"] = round(lat, 7), round(lon, 7)
        elif lat == 0 and lon == 0:
            md.findings.append({"severity": "medium", "detail": "GPS tag is 0,0 (null island): a placeholder or a stripped fix"})
        alt = _rat(g.get(6))
        if alt is not None:
            gps["alt_m"] = round(-alt if g.get(5) in (1, b"\x01") else alt, 1)
        for tag, key in ((17, "img_direction_deg"), (24, "dest_bearing_deg"), (31, "h_positioning_error_m"), (13, "speed")):
            val = _rat(g.get(tag))
            if val is not None:
                gps[key] = round(val, 2)
        if g.get(16):
            gps["img_direction_ref"] = "true north" if str(g.get(16)).startswith("T") else "magnetic north"
        if g.get(29) and g.get(7):
            try:
                h, mi, se = (float(x) for x in (g.get(7) or ()))
                d = dt.datetime.strptime(str(g.get(29)).strip(), "%Y:%m:%d")
                gps["utc"] = (d + dt.timedelta(hours=h, minutes=mi, seconds=se)).replace(tzinfo=dt.UTC).isoformat()
            except (TypeError, ValueError):
                pass
        if g.get(27):
            gps["processing_method"] = str(_clean(g.get(27)))[:40]
        md.gps = gps
    # times
    off = md.exif.get("OffsetTimeOriginal") or md.exif.get("OffsetTime")
    for key, label in (("DateTimeOriginal", "captured (camera clock)"), ("DateTimeDigitized", "digitised"),
                       ("DateTime", "file last changed by software/camera")):
        t = parse_exif_time(md.exif.get(key), off if key != "DateTime" else md.exif.get("OffsetTime"))
        if t:
            md.times.append({"source": f"EXIF {key}", "label": label, "local": md.exif.get(key),
                             "utc": t.astimezone(dt.UTC).isoformat() if t.tzinfo else None,
                             "tz_known": t.tzinfo is not None})
    if off:
        m = re.fullmatch(r"\s*([+-])(\d{2}):?(\d{2})\s*", str(off))
        if m:
            mins = int(m[2]) * 60 + int(m[3])
            md.utc_offset_minutes, md.utc_offset_source = (mins if m[1] == "+" else -mins), "EXIF OffsetTimeOriginal"
    if "utc" in md.gps:
        md.times.append({"source": "EXIF GPS time", "label": "GPS fix (UTC)", "utc": md.gps["utc"], "tz_known": True})
        local = parse_exif_time(md.exif.get("DateTimeOriginal"))
        if local and md.utc_offset_minutes is None:
            gps_t = dt.datetime.fromisoformat(md.gps["utc"]).replace(tzinfo=None)
            diff = round((local - gps_t).total_seconds() / 900) * 15   # offsets come in 15-minute steps
            if abs(diff) <= 14 * 60:
                md.utc_offset_minutes, md.utc_offset_source = diff, "camera clock minus GPS time"
    # thumbnail
    try:
        thumb_ifd = ex.get_ifd(0x0001) if hasattr(ex, "get_ifd") else {}
    except (KeyError, ValueError):
        thumb_ifd = {}
    md.thumbnail["present"] = bool(thumb_ifd)


def _thumbnail_check(raw: bytes, im: Image.Image, md: MediaMetadata) -> None:
    """Compare the EXIF JPEG thumbnail (if any) with the main image."""
    if raw[:2] != b"\xff\xd8":
        return
    i = raw.find(b"\xff\xd8", 4)       # the next SOI after the main one is usually the APP1 thumbnail
    app1_end = raw.find(b"\xff\xdb", 2)
    if i < 0 or app1_end < 0 or i > app1_end + 70000:
        return
    j = raw.find(b"\xff\xd9", i)
    if j < 0:
        return
    th: Image.Image
    try:
        th = Image.open(io.BytesIO(raw[i:j + 2]))
        th.load()
    except Exception:  # noqa: BLE001 - not a thumbnail
        return
    th = th.convert("L")
    if max(th.size) > 640 or min(th.size) < 32:
        return
    main = ImageOps.exif_transpose(im).convert("L")
    ar_main = main.width / main.height
    ar_th = th.width / th.height
    md.thumbnail.update({"present": True, "size": list(th.size)})
    if abs(ar_main - ar_th) > 0.05 and abs(ar_main - 1 / ar_th) > 0.05:
        md.thumbnail["aspect_mismatch"] = True
        md.findings.append({"severity": "medium", "detail": f"embedded thumbnail has aspect {ar_th:.2f} but the image {ar_main:.2f}: "
                                                            "cropped or re-framed after the camera wrote the file"})
        return
    for cand in (main, main.rotate(90, expand=True), main.rotate(-90, expand=True)):
        if abs(cand.width / cand.height - ar_th) < 0.05:
            small = cand.resize(th.size, Image.Resampling.BILINEAR)
            a, b = list(small.getdata()), list(th.getdata())
            diff = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
            md.thumbnail["mean_abs_diff"] = round(diff, 1)
            if diff > 18:
                md.findings.append({"severity": "high", "detail": f"embedded thumbnail differs from the image (mean difference {diff:.0f}/255): "
                                                                  "the picture was changed after the thumbnail was written"})
            return


def _xmp(raw: bytes, md: MediaMetadata) -> None:
    a = raw.find(b"<x:xmpmeta")
    if a < 0:
        a = raw.find(b"<rdf:RDF")
    if a < 0:
        return
    b = raw.find(b"</x:xmpmeta>", a)
    end = b + len(b"</x:xmpmeta>") if b > 0 else raw.find(b"</rdf:RDF>", a) + len(b"</rdf:RDF>")
    if end <= a:
        return
    packet = raw[a:end].decode("utf-8", errors="replace")
    lead = raw[max(0, a - 4096):a]
    if "<!DOCTYPE" in packet or "<!ENTITY" in packet or b"<!DOCTYPE" in lead or b"<!ENTITY" in lead:   # no DTDs or entities in real XMP: refuse expansion tricks
        md.xmp["error"] = "XMP packet with a DTD or entities: not parsed"
        return
    try:
        root = ET.fromstring(packet)  # noqa: S314 - DTD/entities rejected above; expat never fetches external resources
    except ET.ParseError:
        md.xmp["error"] = "unparseable XMP packet"
        return
    want = {"CreateDate", "ModifyDate", "MetadataDate", "DateCreated", "CreatorTool", "City", "State", "Country",
            "CountryCode", "Location", "Sublocation", "ProvinceState", "CountryName", "WorldRegion", "Headline",
            "description", "title", "Credit", "Source", "DigitalSourceType", "DocumentID", "OriginalDocumentID",
            "InstanceID", "GPSLatitude", "GPSLongitude", "Instructions", "TransmissionReference"}
    personal = {"creator", "rights", "AuthorsPosition", "CaptionWriter", "CreatorContactInfo", "Owner", "By-line", "OwnerName"}

    def local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    for el in root.iter():
        name = local(el.tag)
        for k, v in el.attrib.items():  # attribute form: <rdf:Description photoshop:City="Paris">
            lk = local(k)
            if lk in personal:
                md.withheld.append(f"XMP {lk}")
            elif lk in want and v.strip():
                md.xmp.setdefault(lk, v.strip()[:300])
        if name in personal:
            md.withheld.append(f"XMP {name}")
            continue
        if name in want:
            text = " ".join(t.strip() for t in el.itertext() if t.strip())
            if text:
                md.xmp.setdefault(name, text[:300])
        if name == "li" and el.find("..") is None:
            continue
    # edit history
    for seq in root.iter():
        if local(seq.tag) == "History":
            for li in seq.iter():
                if local(li.tag) == "li":
                    ev = {local(k): v for k, v in li.attrib.items() if local(k) in ("action", "when", "softwareAgent", "changed")}
                    for ch in li:
                        if local(ch.tag) in ("action", "when", "softwareAgent", "changed") and (ch.text or "").strip():
                            ev[local(ch.tag)] = (ch.text or "").strip()
                    if ev:
                        md.edit_history.append({k: str(v)[:120] for k, v in ev.items()})
    md.withheld = sorted(set(md.withheld))
    if md.xmp.get("CreatorTool"):
        md.software.append(md.xmp["CreatorTool"])
    for k in ("City", "Sublocation", "Location", "State", "ProvinceState", "Country", "CountryName", "CountryCode", "WorldRegion"):
        if md.xmp.get(k):
            md.location_fields[f"XMP {k}"] = md.xmp[k]
    for k, label in (("DateCreated", "XMP photoshop:DateCreated"), ("CreateDate", "XMP xmp:CreateDate"), ("ModifyDate", "XMP xmp:ModifyDate")):
        if md.xmp.get(k):
            t = parse_exif_time(md.xmp[k])
            md.times.append({"source": label, "label": "per XMP", "local": md.xmp[k],
                             "utc": t.astimezone(dt.UTC).isoformat() if t and t.tzinfo else None, "tz_known": bool(t and t.tzinfo)})


IIM = {(2, 5): "ObjectName", (2, 25): "Keywords", (2, 55): "DateCreated", (2, 60): "TimeCreated", (2, 80): "By-line",
       (2, 90): "City", (2, 92): "Sub-location", (2, 95): "Province-State", (2, 100): "CountryCode", (2, 101): "CountryName",
       (2, 105): "Headline", (2, 110): "Credit", (2, 115): "Source", (2, 116): "CopyrightNotice", (2, 120): "Caption",
       (2, 122): "CaptionWriter", (2, 85): "By-lineTitle"}
IIM_PERSONAL = {"By-line", "CaptionWriter", "By-lineTitle", "CopyrightNotice"}


def _iptc(raw: bytes, md: MediaMetadata) -> None:
    """IPTC-IIM from a JPEG APP13 'Photoshop 3.0' 8BIM resource 0x0404."""
    pos = 2
    while pos + 4 < len(raw) and raw[pos] == 0xFF:
        marker = raw[pos + 1]
        if marker in (0xD9, 0xDA):
            break
        seglen = struct.unpack(">H", raw[pos + 2:pos + 4])[0]
        seg = raw[pos + 4:pos + 2 + seglen]
        if marker == 0xED and seg.startswith(b"Photoshop 3.0\x00"):
            p = len(b"Photoshop 3.0\x00")
            while p + 12 <= len(seg) and seg[p:p + 4] == b"8BIM":
                rid = struct.unpack(">H", seg[p + 4:p + 6])[0]
                nlen = seg[p + 6]
                q = p + 7 + nlen + ((nlen + 1) % 2)
                if q + 4 > len(seg):
                    break
                size = struct.unpack(">I", seg[q:q + 4])[0]
                data = seg[q + 4:q + 4 + size]
                if rid == 0x0404:
                    _iim(data, md)
                p = q + 4 + size + (size % 2)
        pos += 2 + seglen


def _iim(data: bytes, md: MediaMetadata) -> None:
    i = 0
    while i + 5 <= len(data) and data[i] == 0x1C:
        rec, ds = data[i + 1], data[i + 2]
        n = struct.unpack(">H", data[i + 3:i + 5])[0]
        val = data[i + 5:i + 5 + n]
        i += 5 + n
        name = IIM.get((rec, ds))
        if not name:
            continue
        if name in IIM_PERSONAL:
            md.withheld.append(f"IPTC {name}")
            continue
        s = val.decode("utf-8", errors="replace").strip()
        if name == "Keywords":
            md.iptc.setdefault("Keywords", []).append(s[:60])
        else:
            md.iptc[name] = s[:400]
    for k in ("City", "Sub-location", "Province-State", "CountryName", "CountryCode"):
        if md.iptc.get(k):
            md.location_fields[f"IPTC {k}"] = md.iptc[k]
    if md.iptc.get("DateCreated"):
        d = md.iptc["DateCreated"]
        tm = md.iptc.get("TimeCreated", "")
        try:
            base = dt.datetime.strptime(d[:8], "%Y%m%d")
            t = base
            tz = None
            mt = re.fullmatch(r"(\d{2})(\d{2})(\d{2})([+-]\d{4})?", tm)
            if mt:
                t = base.replace(hour=int(mt[1]), minute=int(mt[2]), second=int(mt[3]))
                if mt[4]:
                    sign = 1 if mt[4][0] == "+" else -1
                    tz = dt.timezone(sign * dt.timedelta(hours=int(mt[4][1:3]), minutes=int(mt[4][3:5])))
                    t = t.replace(tzinfo=tz)
            md.times.append({"source": "IPTC DateCreated", "label": "per IPTC", "local": f"{d} {tm}".strip(),
                             "utc": t.astimezone(dt.UTC).isoformat() if tz else None, "tz_known": tz is not None})
        except ValueError:
            pass
    md.withheld = sorted(set(md.withheld))


FILENAME_PATTERNS: list[tuple[str, str, str]] = [
    (r"PXL_(\d{8})_(\d{6})", "Google Pixel camera (time is UTC)", "utc"),
    (r"IMG-(\d{8})-WA\d+", "WhatsApp (date the file was received or saved)", "date"),
    (r"VID-(\d{8})-WA\d+", "WhatsApp video (date received or saved)", "date"),
    (r"FB_IMG_(\d{13})", "saved from Facebook (unix ms when saved)", "unix_ms"),
    (r"Screenshot_(\d{8})[-_](\d{6})", "Android screenshot", "local"),
    (r"Screenshot (\d{4}-\d{2}-\d{2}) at (\d{1,2}\.\d{2}\.\d{2})", "macOS screenshot", "local_mac"),
    (r"signal-(\d{4}-\d{2}-\d{2})-(\d{6})", "Signal export", "local_dash"),
    (r"photo_(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})", "Telegram Desktop export", "local_tg"),
    (r"(?:IMG|VID|MVIMG|PANO|BURST)_(\d{8})_(\d{6})", "Android camera (local time)", "local"),
    (r"(?<!\d)(\d{8})_(\d{6})(?!\d)", "Samsung/Android camera (local time)", "local"),
    (r"(?<!\d)(1[4-9]\d{11})(?!\d)", "unix milliseconds in the name", "unix_ms"),
    (r"(?<!\d)(1[4-9]\d{8})(?!\d)", "unix seconds in the name", "unix_s"),
]


def filename_clues(name: str) -> dict[str, Any]:
    out: dict[str, Any] = {"name": Path(name).name[:120]}
    for pat, label, kind in FILENAME_PATTERNS:
        m = re.search(pat, name)
        if not m:
            continue
        try:
            if kind == "utc":
                t = dt.datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S").replace(tzinfo=dt.UTC)
            elif kind == "date":
                t = dt.datetime.strptime(m[1], "%Y%m%d")
            elif kind == "unix_ms":
                t = dt.datetime.fromtimestamp(int(m[1]) / 1000, dt.UTC)
            elif kind == "unix_s":
                t = dt.datetime.fromtimestamp(int(m[1]), dt.UTC)
            elif kind == "local_mac":
                t = dt.datetime.strptime(f"{m[1]} {m[2]}", "%Y-%m-%d %H.%M.%S")
            elif kind == "local_dash":
                t = dt.datetime.strptime(m[1] + m[2], "%Y-%m-%d%H%M%S")
            elif kind == "local_tg":
                t = dt.datetime.strptime(f"{m[1]} {m[2]}", "%Y-%m-%d %H-%M-%S")
            else:
                t = dt.datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S")
        except (ValueError, OverflowError):
            continue
        if not dt.datetime(2000, 1, 1) <= t.replace(tzinfo=None) <= dt.datetime(2100, 1, 1):
            continue
        out.update({"pattern": label, "time": t.isoformat(), "tz_known": t.tzinfo is not None})
        if "WhatsApp" in label or "Telegram" in label or "Signal" in label or "Facebook" in label:
            out["note"] = "messaging apps strip camera metadata; this is when the file was handled, not when it was shot"
        break
    return out


def analyze_metadata(path: str | Path, original_name: str | None = None) -> MediaMetadata:
    p = Path(path)
    raw = p.read_bytes()
    md = MediaMetadata(file=p.name)
    with Image.open(io.BytesIO(raw)) as im:
        md.format, md.width, md.height = im.format or "unknown", im.width, im.height
        _exif(im, md)
        if md.format == "JPEG":
            _thumbnail_check(raw, im, md)
    _xmp(raw, md)
    if raw[:2] == b"\xff\xd8":
        _iptc(raw, md)
    md.filename = filename_clues(original_name or p.name)
    if md.filename.get("time"):
        md.times.append({"source": "file name", "label": md.filename.get("pattern", ""), "local": md.filename["time"],
                         "utc": md.filename["time"] if md.filename.get("tz_known") else None, "tz_known": bool(md.filename.get("tz_known"))})
    md.software = list(dict.fromkeys(md.software))
    # consistency findings
    sw = " ".join(md.software).lower()
    if any(k in sw for k in ("photoshop", "gimp", "lightroom", "snapseed", "picsart", "facetune", "canva", "affinity", "pixelmator")):
        md.findings.append({"severity": "medium", "detail": f"edited with {', '.join(dict.fromkeys(md.software))[:80]}"})
    if md.edit_history:
        md.findings.append({"severity": "medium", "detail": f"XMP edit history has {len(md.edit_history)} step(s)"})
    orig = parse_exif_time(md.exif.get("DateTimeOriginal"))
    mod = parse_exif_time(md.exif.get("DateTime"))
    if orig and mod and (mod - orig).total_seconds() > 120:
        md.findings.append({"severity": "low", "detail": f"modified {mod - orig} after capture (DateTime vs DateTimeOriginal)"})
    if not md.exif and not md.xmp and not md.iptc:
        md.findings.append({"severity": "info", "detail": "no camera metadata: typical of social-media or messaging-app copies"})
    if md.xmp.get("DigitalSourceType") and "trainedAlgorithmic" in md.xmp["DigitalSourceType"]:
        md.findings.append({"severity": "high", "detail": "XMP declares the image AI-generated (trainedAlgorithmicMedia)"})
    return md

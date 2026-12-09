"""Media provenance: content credentials (C2PA), AI-generation declarations, generator fingerprints.

Detects, from the file bytes:
* C2PA manifests: JPEG APP11 JUMBF segments and PNG `caBX` chunks (label `c2pa`)
* IPTC DigitalSourceType in XMP (e.g. trainedAlgorithmicMedia = AI-generated)
* generator fingerprints: Stable Diffusion WebUI `parameters`, ComfyUI `prompt`/`workflow`
  PNG text chunks, and EXIF/XMP software tags

Presence is evidence, absence is not: most platforms strip metadata on upload. C2PA
signatures are validated only if the optional `c2pa` package is installed; otherwise
the report says the manifest was detected but NOT validated.
"""

from __future__ import annotations

import json
import re
import struct
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

AI_SOURCE_TYPES = {
    "trainedAlgorithmicMedia": "created by a generative AI model",
    "compositeWithTrainedAlgorithmicMedia": "composite that includes generative AI elements",
    "algorithmicMedia": "created algorithmically (not from a camera)",
    "compositeSynthetic": "composite including synthetic elements",
    "digitalCapture": "captured by a digital camera",
    "negativeFilm": "scanned from negative film",
    "positiveFilm": "scanned from positive film",
    "screenCapture": "screen capture",
    "digitalArt": "digital art created by a person",
}
GENERATOR_HINTS = re.compile(r"(stable diffusion|midjourney|dall[-·.\s]?e|firefly|imagen|flux|comfyui|novelai|leonardo|ideogram|sdxl)", re.I)


@dataclass
class Provenance:
    format: str
    c2pa_present: bool = False
    c2pa_validated: bool | None = None       # integrity: manifest and hashes intact. None = not attempted
    c2pa_signer_trusted: bool | None = None  # signer chains to a trust list (a valid test signature is untrusted)
    c2pa_summary: dict[str, Any] | None = None
    c2pa_claim_generator_hint: str | None = None
    digital_source_type: str | None = None
    digital_source_meaning: str | None = None
    generator_fingerprints: list[str] = field(default_factory=list)
    software: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _jpeg_segments(b: bytes) -> list[tuple[int, bytes]]:
    out, i = [], 2
    while i + 4 <= len(b) and b[i] == 0xFF:
        marker = b[i + 1]
        if marker in (0xD9, 0xDA):  # EOI / start of scan: metadata segments are done
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            i += 2
            continue
        ln = struct.unpack(">H", b[i + 2:i + 4])[0]
        out.append((marker, b[i + 4:i + 2 + ln]))
        i += 2 + ln
    return out


def _png_chunks(b: bytes) -> list[tuple[bytes, bytes]]:
    out, i = [], 8
    while i + 12 <= len(b):
        ln = struct.unpack(">I", b[i:i + 4])[0]
        typ = b[i + 4:i + 8]
        out.append((typ, b[i + 8:i + 8 + ln]))
        i += 12 + ln
        if typ == b"IEND":
            break
    return out


def _png_text(typ: bytes, data: bytes) -> tuple[str, str] | None:
    try:
        if typ == b"tEXt":
            k, v = data.split(b"\0", 1)
            return k.decode("latin-1"), v.decode("latin-1", "replace")
        if typ == b"zTXt":
            k, rest = data.split(b"\0", 1)
            return k.decode("latin-1"), zlib.decompress(rest[1:]).decode("latin-1", "replace")
        if typ == b"iTXt":
            k, rest = data.split(b"\0", 1)
            comp, _method = rest[0], rest[1]
            _lang, rest = rest[2:].split(b"\0", 1)
            _tk, text = rest.split(b"\0", 1)
            return k.decode("latin-1"), (zlib.decompress(text) if comp else text).decode("utf-8", "replace")
    except (ValueError, zlib.error, IndexError):
        return None
    return None


def _scan_xmp(xmp: str, p: Provenance) -> None:
    m = re.search(r"DigitalSourceType[^>]*?(?:>|=\")\s*(?:[^<\"]*/)?([A-Za-z]+)", xmp)
    if m and m.group(1) in AI_SOURCE_TYPES:
        p.digital_source_type = m.group(1)
        p.digital_source_meaning = AI_SOURCE_TYPES[m.group(1)]
    for tag in ("CreatorTool", "Software", "softwareAgent"):
        for v in re.findall(rf"{tag}(?:=\"|>)([^\"<]{{1,120}})", xmp):
            if v not in p.software:
                p.software.append(v.strip())
    if "c2pa" in xmp.lower() and not p.c2pa_present:
        p.notes.append("XMP references C2PA (manifest may be stored externally or was stripped)")


INTEGRITY_FAIL = ("mismatch", "invalid", "missing", "malformed", "revoked", "expired")


def classify_status(codes: list[str]) -> tuple[bool, bool]:
    """C2PA validation codes -> (integrity_ok, signer_trusted)."""
    integrity = not any(c.endswith(INTEGRITY_FAIL) for c in codes)
    trusted = integrity and not any(c.endswith("untrusted") for c in codes)
    return integrity, trusted


def _try_validate(path: Path, p: Provenance) -> None:
    try:
        import c2pa  # type: ignore  # optional dependency
    except ImportError:
        p.notes.append("C2PA manifest detected but NOT cryptographically validated (pip install c2pa-python to validate)")
        return
    try:
        reader = c2pa.Reader.from_file(str(path)) if hasattr(c2pa.Reader, "from_file") else c2pa.Reader(str(path))
        store = json.loads(reader.json())
        active = store.get("manifests", {}).get(store.get("active_manifest", ""), {})
        status = store.get("validation_status") or []
        p.c2pa_validated, p.c2pa_signer_trusted = classify_status([str(s.get("code", "")) for s in status])
        if p.c2pa_validated and not p.c2pa_signer_trusted:
            p.notes.append("C2PA content is intact, but the signer is not on a trust list: who signed it is unverified")
        elif not p.c2pa_validated:
            p.notes.append("C2PA integrity check FAILED: the content or manifest was altered after signing")
        p.c2pa_summary = {"claim_generator": active.get("claim_generator"), "title": active.get("title"),
                          "signature_issuer": (active.get("signature_info") or {}).get("issuer"),
                          "actions": [a.get("action") for asr in active.get("assertions", []) if asr.get("label", "").startswith("c2pa.actions")
                                      for a in asr.get("data", {}).get("actions", [])][:12],
                          "validation_status": [s.get("code") for s in status][:10]}
    except Exception as e:  # noqa: BLE001 - library errors vary by version; report, never crash
        p.c2pa_validated = False
        p.notes.append(f"C2PA validation failed: {type(e).__name__}: {str(e)[:160]}")


def analyze_provenance(path: str | Path) -> Provenance:
    path = Path(path)
    b = path.read_bytes()
    if b[:3] == b"\xff\xd8\xff":
        p = Provenance("jpeg")
        for marker, data in _jpeg_segments(b):
            if marker == 0xEB and (b"jumb" in data[:64] or b"c2pa" in data[:256]):
                p.c2pa_present = True
            elif marker == 0xE1 and data.startswith(b"http://ns.adobe.com/xap/1.0/\0"):
                _scan_xmp(data[29:].decode("utf-8", "replace"), p)
            elif marker == 0xE1 and data.startswith(b"Exif\0\0"):
                for m in re.findall(rb"[\x20-\x7e]{4,80}", data[:4096]):
                    if GENERATOR_HINTS.search(m.decode()):
                        p.generator_fingerprints.append(f"EXIF text: {m.decode()[:80]}")
    elif b[:8] == b"\x89PNG\r\n\x1a\n":
        p = Provenance("png")
        for typ, data in _png_chunks(b):
            if typ == b"caBX":
                p.c2pa_present = True
            elif typ in (b"tEXt", b"zTXt", b"iTXt"):
                kv = _png_text(typ, data)
                if not kv:
                    continue
                k, v = kv
                if k == "XML:com.adobe.xmp":
                    _scan_xmp(v, p)
                elif k == "parameters" and ("Steps:" in v or "Sampler:" in v):
                    p.generator_fingerprints.append("Stable Diffusion WebUI generation parameters embedded")
                elif k in ("prompt", "workflow") and v.lstrip().startswith("{"):
                    p.generator_fingerprints.append(f"ComfyUI '{k}' graph embedded")
                elif k.lower() in ("software", "source", "comment") and GENERATOR_HINTS.search(v):
                    p.generator_fingerprints.append(f"{k}: {v[:80]}")
                elif k.lower() == "software":
                    p.software.append(v[:120])
    elif b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        p = Provenance("webp")
        if b"C2PA" in b or b"c2pa" in b[:200_000]:
            p.c2pa_present = True
        i = b.find(b"XMP ")
        if i > 0:
            _scan_xmp(b[i + 8:i + 8 + 65536].decode("utf-8", "replace"), p)
    else:
        return Provenance("unknown", notes=["unsupported format for provenance analysis"])
    for s in p.software:
        if GENERATOR_HINTS.search(s) and f"software: {s}" not in p.generator_fingerprints:
            p.generator_fingerprints.append(f"software: {s}")
    if p.c2pa_present:
        _try_validate(path, p)
    if not (p.c2pa_present or p.digital_source_type or p.generator_fingerprints):
        p.notes.append("no provenance signals found; absence proves nothing (platforms usually strip metadata)")
    return p

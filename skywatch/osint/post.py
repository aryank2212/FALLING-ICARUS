"""Public-post verification: is this post's content what it claims to be?

Given the URL of a PUBLIC post or article (and optionally the media file), combine:
* link analysis (where the URL really goes, phishing indicators)
* published page metadata (OpenGraph / Twitter card / JSON-LD): title, description, image,
  publication time. Author/creator/account fields are DROPPED, and profile links are never
  followed. This verifies content, it does not profile people.
* archive history (did this page exist earlier than claimed?)
* the post's image: provenance (C2PA, AI-generation declarations) and forensics hints
* reverse-image-search hand-off links for the analyst (no scraping of search engines)
* consistency findings between claims, metadata, archive and media
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

from ..config import data_dir
from ..imaging.core import load
from .archive import archive_report
from .fetch import FetchBlocked, SafeFetcher
from .forensics import analyze_forensics
from .links import analyze as analyze_link
from .provenance import analyze_provenance

# ALLOWLIST: only these keys are ever read. Author/creator/profile/account keys are never collected.
KEEP_META = {"og:title", "og:description", "og:image", "og:image:secure_url", "og:url", "og:site_name", "og:type",
             "article:published_time", "article:modified_time", "twitter:card", "twitter:title", "twitter:description",
             "twitter:image", "description", "date", "pubdate"}
KEEP_JSONLD = {"@type", "headline", "name", "description", "datePublished", "dateModified", "uploadDate", "image",
               "thumbnailUrl", "contentUrl", "contentLocation", "locationCreated"}
MAX_IMAGE_BYTES = 10_000_000


class _MetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.jsonld: list[str] = []
        self.title = ""
        self._in_title = self._in_ld = False
        self._buf = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta":
            key = (a.get("property") or a.get("name") or a.get("itemprop") or "").strip().lower()
            if key in KEEP_META and a.get("content") and key not in self.meta:
                self.meta[key] = a["content"].strip()[:1000]
        elif tag == "script" and a.get("type", "").lower() == "application/ld+json":
            self._in_ld, self._buf = True, ""
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_ld:
            self._in_ld = False
            if len(self.jsonld) < 5:
                self.jsonld.append(self._buf[:200_000])
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_ld:
            self._buf += data
        elif self._in_title and len(self.title) < 300:
            self.title += data.strip()


def _clean_jsonld(raw: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def visit(node: Any) -> None:
        if isinstance(node, list):
            for n in node[:20]:
                visit(n)
        elif isinstance(node, dict):
            if "@graph" in node:
                visit(node["@graph"])
            kept = {k: node[k] for k in KEEP_JSONLD if k in node}
            for k, v in list(kept.items()):  # flatten nested objects to safe scalar summaries
                if isinstance(v, dict):
                    kept[k] = v.get("url") or v.get("name") or None
                elif isinstance(v, list):
                    kept[k] = [x.get("url") if isinstance(x, dict) else x for x in v][:5]
            if len(kept) > 1:
                out.append(kept)

    for r in raw:
        try:
            visit(json.loads(r))
        except json.JSONDecodeError:
            continue
    return out[:5]


def _parse_time(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    s = s.strip().replace("Z", "+00:00")
    for fmt in (None, "%Y:%m:%d %H:%M:%S"):
        try:
            t = dt.datetime.fromisoformat(s) if fmt is None else dt.datetime.strptime(s, fmt)
            return t if t.tzinfo else t.replace(tzinfo=dt.UTC)
        except ValueError:
            continue
    return None


def reverse_search_links(image_url: str) -> dict[str, str]:
    """Hand-off links the analyst can open. Nothing is fetched or scraped here."""
    u = quote(image_url, safe="")
    return {
        "google_lens": f"https://lens.google.com/uploadbyurl?url={u}",
        "bing": f"https://www.bing.com/images/search?view=detailv2&iss=sbi&q=imgurl:{u}",
        "tineye": f"https://tineye.com/search?url={u}",
        "yandex": f"https://yandex.com/images/search?rpt=imageview&url={u}",
    }


@dataclass
class Finding:
    id: str
    severity: str  # info | low | medium | high
    detail: str
    based_on: list[str]


@dataclass
class PostReport:
    url: str
    claimed_time: str | None = None
    claimed_place: str | None = None
    link: dict[str, Any] = field(default_factory=dict)
    page: dict[str, Any] = field(default_factory=dict)
    archive: dict[str, Any] = field(default_factory=dict)
    media: list[dict[str, Any]] = field(default_factory=list)
    reverse_search: dict[str, str] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    privacy_note: str = ("Author, creator and account fields are not collected and profile links are not followed: "
                         "this verifies content, not people.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _media_entry(path: Path, source: str, out_dir: Path) -> dict[str, Any]:
    _, md = load(path)
    prov = analyze_provenance(path).to_dict()
    fx = analyze_forensics(path, out_dir).to_dict()
    return {"source": source, "file": str(path), "sha256": md.sha256, "size": [md.width, md.height],
            "exif_datetime_original": md.fields.get("DateTimeOriginal"), "exif_software": md.fields.get("Software"),
            "gps_present": md.has_gps, "provenance": prov,
            "forensics": {k: fx[k] for k in ("jpeg_quality_estimate", "jpeg_tables_standard", "ela", "artifacts")}}


def _download_image(url: str, f: SafeFetcher, out_dir: Path) -> Path:
    big = SafeFetcher(f.resolver, f.transport, max(f.timeout_s, 20.0), MAX_IMAGE_BYTES, f.max_hops)
    r = big.get(url, accept="image/avif,image/webp,image/png,image/jpeg,*/*;q=0.5")
    if r.status != 200:
        raise LookupError(f"image HTTP {r.status}")
    if r.truncated:
        raise LookupError("image larger than 10 MB")
    b = r.body
    if not (b[:3] == b"\xff\xd8\xff" or b[:8] == b"\x89PNG\r\n\x1a\n" or (b[:4] == b"RIFF" and b[8:12] == b"WEBP")):
        raise LookupError(f"not a JPEG/PNG/WebP image (content-type {r.content_type[:40]})")
    ext = ".jpg" if b[:3] == b"\xff\xd8\xff" else ".png" if b[:4] == b"\x89PNG" else ".webp"
    p = out_dir / f"post_image_{hashlib.sha256(b).hexdigest()[:16]}{ext}"
    p.write_bytes(b)
    return p


def consistency(rep: PostReport) -> list[Finding]:
    out: list[Finding] = []
    claimed = _parse_time(rep.claimed_time)
    published = _parse_time(rep.page.get("published_time"))
    first_seen = _parse_time((rep.archive.get("timeline") or {}).get("first_seen_utc"))
    if claimed and published and abs((published - claimed).total_seconds()) > 2 * 86400:
        out.append(Finding("claim_vs_published", "medium",
                           f"claimed time {claimed.date()} differs from the page's published time {published.date()}", ["page"]))
    stated = claimed or published
    if first_seen and stated and first_seen < stated - dt.timedelta(days=1):
        out.append(Finding("archived_before_claim", "high",
                           f"the URL was archived on {first_seen.date()}, before the claimed/published time "
                           f"{stated.date()}: the content may be older than claimed", ["archive"]))
    for m in rep.media:
        exif_t = _parse_time(m.get("exif_datetime_original"))
        ref = claimed or published
        if exif_t and ref and abs((ref - exif_t).total_seconds()) > 7 * 86400:
            out.append(Finding("exif_vs_claim", "medium",
                               f"camera timestamp {exif_t.date()} is far from the claimed/published time {ref.date()} "
                               "(camera clocks can be wrong; check)", [f"media:{m['source']}"]))
        prov = m.get("provenance") or {}
        if prov.get("digital_source_type") in ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "algorithmicMedia"):
            out.append(Finding("declared_ai_generated", "high", f"image metadata declares it {prov.get('digital_source_meaning')}",
                               [f"media:{m['source']}"]))
        if prov.get("generator_fingerprints"):
            out.append(Finding("generator_fingerprint", "high", "; ".join(prov["generator_fingerprints"][:3]), [f"media:{m['source']}"]))
        if prov.get("c2pa_present"):
            v = prov.get("c2pa_validated")
            out.append(Finding("content_credentials", "medium" if v is False else "info",
                               "C2PA content credentials present" + (" and intact" if v else "" if v is None else " but FAILED integrity"),
                               [f"media:{m['source']}"]))
        if (m.get("forensics") or {}).get("ela", {}).get("pattern") == "localized":
            out.append(Finding("ela_localized", "low", "one compact image region compresses differently (splice OR sharpest object)",
                               [f"media:{m['source']}"]))
    if rep.link.get("risk") == "high":
        out.append(Finding("link_risk", "high", "the URL itself shows phishing indicators", ["link"]))
    return out


def verify_post(url: str, media_files: Sequence[str | Path] | None = None, claimed_time: str | None = None,
                claimed_place: str | None = None, f: SafeFetcher | None = None, out_dir: str | Path | None = None,
                with_archive: bool = True) -> PostReport:
    f = f or SafeFetcher()
    out = Path(out_dir or f"{data_dir()}/verify") / hashlib.sha256(url.encode()).hexdigest()[:12]
    out.mkdir(parents=True, exist_ok=True)
    rep = PostReport(url=url[:2000], claimed_time=claimed_time, claimed_place=(claimed_place or "")[:200] or None)
    errs = (LookupError, FetchBlocked, ValueError, KeyError, OSError)
    lk = analyze_link(url, fetch=False)
    rep.link = {"risk": lk.risk, "registered_domain": lk.registered_domain, "indicators": [asdict(i) for i in lk.indicators]}
    page_url = url
    if not any(i.id in ("dangerous_scheme", "userinfo") for i in lk.indicators):  # never fetch these
        try:
            r = f.get(url, accept="text/html,application/xhtml+xml")
            page_url = r.final_url
            p = _MetaParser()
            if "html" in r.content_type.lower():
                p.feed(r.text())
            m = p.meta
            img = m.get("og:image:secure_url") or m.get("og:image") or m.get("twitter:image")
            rep.page = {"status": r.status, "final_url": r.final_url, "redirects": len(r.chain) - 1,
                        "title": m.get("og:title") or m.get("twitter:title") or p.title or None,
                        "description": m.get("og:description") or m.get("twitter:description") or m.get("description"),
                        "site_name": m.get("og:site_name"), "type": m.get("og:type"),
                        "published_time": m.get("article:published_time") or m.get("date") or m.get("pubdate"),
                        "modified_time": m.get("article:modified_time"),
                        "image_url": urljoin(r.final_url, img) if img else None,
                        "structured_data": _clean_jsonld(p.jsonld),
                        "note": None if m else "no page metadata (the platform may require login or JavaScript)"}
            if not rep.page["published_time"]:
                for d in rep.page["structured_data"]:
                    if d.get("datePublished") or d.get("uploadDate"):
                        rep.page["published_time"] = d.get("datePublished") or d.get("uploadDate")
                        break
        except errs as e:
            rep.errors["page"] = f"{type(e).__name__}: {str(e)[:200]}"
    if with_archive:
        try:
            rep.archive = archive_report(page_url, f).to_dict()
        except errs as e:
            rep.errors["archive"] = f"{type(e).__name__}: {str(e)[:200]}"
    img_url = rep.page.get("image_url")
    if img_url and urlsplit(img_url).scheme in ("http", "https"):
        rep.reverse_search = reverse_search_links(img_url)
        try:
            rep.media.append(_media_entry(_download_image(img_url, f, out), "post_image", out))
        except errs as e:
            rep.errors["post_image"] = f"{type(e).__name__}: {str(e)[:200]}"
    for i, mf in enumerate(media_files or []):
        try:
            rep.media.append(_media_entry(Path(mf), f"file{i + 1}", out))
        except errs as e:
            rep.errors[f"file{i + 1}"] = f"{type(e).__name__}: {str(e)[:200]}"
    rep.findings = consistency(rep)
    (out / "verification.json").write_text(json.dumps(rep.to_dict(), indent=2, default=str))
    return rep

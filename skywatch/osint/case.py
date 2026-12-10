"""Investigate anything: one case that runs every relevant collector and fuses the results (#57).

Input is whatever the analyst has: images, videos, links to posts or pages, domains, IP addresses,
captions, a claimed place and time. The engine works out what each input is, runs the collectors
that apply, in parallel, and fuses them into one evidence board:

* **location**: candidates from GPS (photo or video), coordinates and plus codes in text, IPTC/XMP
  place fields, OCR'd names searched in OpenStreetMap, pairs of names found near each other,
  postcodes, country priors (phone codes, domains, language, currency, street words, the camera's
  UTC offset), and an optional sun-elevation band from a measured shadow; ranked, with map links
* **time**: every timestamp found (EXIF, GPS, file name, video, post IDs, platform metadata,
  archive first-seen, page dates) on one timeline, with contradictions called out
* **authenticity**: edit software and history, thumbnail mismatch, C2PA / AI-generation
  declarations, ELA and noise hints
* **infrastructure**: domain registration, DNS, certificates, hosting, open ports, tech stack,
  trackers, mail security, scan history, lookalikes
* **leads**: reverse image search, map and imagery links, archive and infrastructure links

Every collector output is logged as a graded, hash-chained source, so the report (and the agent
that reasons over it, agent/case_agent.py) can cite exactly where each statement came from.

Privacy gate (enforced here, not just in prompts): when media is present, location searches and
GPS values are used only if the scene is declared public. A private home or interior keeps them
locked and the report lists what the image exposes instead. People are never identified.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import ipaddress
import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from PIL import Image, ImageStat

from ..agent.memory import ClaimGraph
from ..imaging.clean import blur_boxes, detect_faces
from ..imaging.core import fit, load
from . import clues as cl
from . import geo
from .fetch import FetchBlocked, SafeFetcher
from .geo import (
    Candidate,
    Gazetteer,
    Overpass,
    claimed_vs,
    haversine_m,
    pair_search,
    parse_offset,
    radius_for,
    rank_candidates,
    sun_band,
    tz_offset_countries,
)

URL_RE = re.compile(r"https?://[^\s<>\"'`]+", re.I)
BARE_DOMAIN = re.compile(r"(?<![@\w./-])((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24})(?![\w-])", re.I)
IP_RE = re.compile(r"(?<![\d.])((?:\d{1,3}\.){3}\d{1,3})(?![\d.])|(?<![\w:])((?:[0-9a-f]{1,4}:){2,7}[0-9a-f]{1,4})(?![\w:])", re.I)
COMMON_FILE_EXT = {"jpg", "jpeg", "png", "gif", "webp", "mp4", "mov", "pdf", "txt", "html", "php", "js", "css", "json"}
PLATFORM_HOSTS = {"x.com", "twitter.com", "youtube.com", "youtu.be", "tiktok.com", "instagram.com", "facebook.com", "fb.com",
                  "threads.net", "threads.com", "bsky.app", "reddit.com", "t.me", "telegram.me", "discord.com", "linkedin.com",
                  "google.com", "wikipedia.org", "wikimedia.org", "github.com", "medium.com", "vk.com", "weibo.com",
                  "mastodon.social", "archive.org", "archive.ph", "pinterest.com", "flickr.com", "imgur.com"}
SCENES = ("public", "private", "unsure")
GRADE = {"metadata": "D", "ocr": "A", "forensics": "A", "provenance": "A", "faces": "A", "video": "D", "clues": "A",
         "gazetteer": "C", "overpass": "C", "geo_fusion": "A", "tz": "A", "sun": "A", "domain": "B", "infra": "C",
         "link": "A", "unfurl": "A", "social": "C", "page": "C", "archive": "B", "ip": "C", "input": "D", "claimed": "E"}


@dataclass
class CaseInput:
    text: str = ""
    files: list[tuple[Path, str]] = field(default_factory=list)   # (stored path, original file name)
    claimed_place: str | None = None
    claimed_time: str | None = None
    scene: str = "unsure"                # the analyst's declaration: public | private | unsure
    hide_addresses: bool = False
    deep: bool = False                   # lookalike domains (many DNS queries)
    online: bool = True
    shadow: dict[str, Any] | None = None  # {"utc": iso, "elevation_deg": x, "shadow_azimuth_deg": y|None}
    ocr_langs: list[str] | None = None


@dataclass
class CaseReport:
    case_id: str
    created_utc: str
    inputs: dict[str, Any]
    scene: dict[str, Any]
    media: list[dict[str, Any]] = field(default_factory=list)
    links: list[dict[str, Any]] = field(default_factory=list)
    hosts: list[dict[str, Any]] = field(default_factory=list)
    ips: list[dict[str, Any]] = field(default_factory=list)
    text: dict[str, Any] = field(default_factory=dict)
    location: dict[str, Any] = field(default_factory=dict)
    time: dict[str, Any] = field(default_factory=dict)
    authenticity: list[dict[str, Any]] = field(default_factory=list)
    leads: dict[str, Any] = field(default_factory=dict)
    findings: list[dict[str, Any]] = field(default_factory=list)
    privacy_audit: list[str] = field(default_factory=list)
    sources: dict[str, Any] = field(default_factory=dict)
    evidence_chain_head: str = ""
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    agent_report: dict[str, Any] | None = None
    signed_at: str | None = None
    signature: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- input classification
def classify_text(text: str) -> dict[str, Any]:
    urls = [u.rstrip(".,);]>'\"") for u in URL_RE.findall(text or "")]
    rest = URL_RE.sub(" ", text or "")
    ips = []
    for m in IP_RE.finditer(rest):
        cand = m.group(1) or m.group(2)
        try:
            ipaddress.ip_address(cand)
            ips.append(cand)
        except ValueError:
            continue
    rest2 = IP_RE.sub(" ", rest)
    domains = []
    for m in BARE_DOMAIN.finditer(rest2):
        d = m.group(1).lower().rstrip(".")
        tld = d.rsplit(".", 1)[-1]
        if tld in COMMON_FILE_EXT or len(d) < 4 or d.replace(".", "").isdigit():
            continue
        if re.search(rf"[\w.+-]+@{re.escape(m.group(1))}", rest2):   # e-mail addresses are not domains to investigate
            continue
        domains.append(d)
    return {"urls": list(dict.fromkeys(urls))[:10], "domains": list(dict.fromkeys(domains))[:10],
            "ips": list(dict.fromkeys(ips))[:10], "free_text": re.sub(r"\s+", " ", rest).strip()[:5000]}


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def _is_platform(host: str) -> bool:
    return any(host == p or host.endswith("." + p) for p in PLATFORM_HOSTS)


def _sniff(path: Path) -> str:
    head = path.read_bytes()[:16]
    if head[:3] == b"\xff\xd8\xff" or head[:8] == b"\x89PNG\r\n\x1a\n" or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
        return "image"
    if head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"avif"):
        return "heic"
    from .video import is_video
    if is_video(head):
        return "video"
    return "unknown"


# ---------------------------------------------------------------- engine
class _Ctx:
    def __init__(self, inp: CaseInput, out: Path, f: SafeFetcher, gaz: Gazetteer | None, ovp: Overpass | None):
        self.inp, self.out, self.f, self.gaz, self.ovp = inp, out, f, gaz, ovp
        self.graph = ClaimGraph()
        self.warnings: list[str] = []
        self.timings: dict[str, float] = {}
        self.artifacts: list[str] = []
        import threading
        self.lock = threading.Lock()

    def src(self, tool: str, args: dict[str, Any], data: Any, origin: str, kind: str | None = None) -> str:
        # freeze a copy: the hash chain must cover exactly what was logged, even if the caller edits its dict later
        data = json.loads(json.dumps(data, default=str))
        args = json.loads(json.dumps(args, default=str))
        with self.lock:
            return self.graph.add_source(tool, args, data, GRADE.get(kind or tool, "C"), origin).source_id

    def timed(self, key: str, fn: Callable[[], Any]) -> Any:
        t0 = time.time()
        try:
            return fn()
        finally:
            with self.lock:
                self.timings[key] = round(self.timings.get(key, 0) + time.time() - t0, 2)


def _brightness(im: Image.Image) -> dict[str, Any]:
    g = im.convert("L").resize((64, 64))
    st = ImageStat.Stat(g)
    mean = st.mean[0]
    top = ImageStat.Stat(g.crop((0, 0, 64, 20))).mean[0]
    return {"mean": round(mean, 1), "top_third_mean": round(top, 1),
            "looks": "dark (night or indoor)" if mean < 55 else "bright" if mean > 120 else "medium"}


def _image_item(c: _Ctx, path: Path, name: str, idx: str, origin: str, source_url: str | None = None) -> dict[str, Any]:
    from .forensics import analyze_forensics
    from .metadata import analyze_metadata
    from .ocr import ocr_image
    from .provenance import analyze_provenance
    item: dict[str, Any] = {"id": idx, "kind": "image", "file": path.name, "original_name": name, "origin": origin}
    im, md = c.timed("load", lambda: load(path))
    item.update({"sha256": md.sha256, "width": md.width, "height": md.height, "format": md.format})
    item["source_ids"] = {"input": c.src("media_input", {"file": name, "id": idx}, {"sha256": md.sha256, "size": [md.width, md.height],
                                                                                  "format": md.format, "origin": origin, "url": source_url},
                                         f"local:{path.name}", "input")}
    meta = c.timed("metadata", lambda: analyze_metadata(path, name)).to_dict()
    public = c.inp.scene == "public"
    if meta.get("gps") and not public:
        meta["gps"] = {"present": True, "withheld": "GPS is used only when the scene is declared public"}
    item["metadata"] = meta
    item["source_ids"]["metadata"] = c.src("media_metadata", {"id": idx}, meta, f"local:{path.name}", "metadata")
    try:
        prov = c.timed("provenance", lambda: analyze_provenance(path)).to_dict()
        item["provenance"] = prov
        item["source_ids"]["provenance"] = c.src("provenance", {"id": idx}, prov, f"local:{path.name}")
    except Exception as e:  # noqa: BLE001 - unusual files
        c.warnings.append(f"{idx} provenance: {type(e).__name__}")
    try:
        fx = c.timed("forensics", lambda: analyze_forensics(path, c.out)).to_dict()
        item["forensics"] = {k: fx.get(k) for k in ("jpeg_quality_estimate", "jpeg_tables_standard", "ela", "noise", "artifacts")}
        c.artifacts += list((fx.get("artifacts") or {}).values())
        item["source_ids"]["forensics"] = c.src("forensics", {"id": idx}, item["forensics"], f"local:{path.name}")
    except Exception as e:  # noqa: BLE001
        c.warnings.append(f"{idx} forensics: {type(e).__name__}")
    ocr = c.timed("ocr", lambda: ocr_image(im, c.inp.ocr_langs)).to_dict()
    item["ocr"] = {k: ocr[k] for k in ("lines", "text", "osd", "langs_used", "warnings", "elapsed_s")}
    item["source_ids"]["ocr"] = c.src("ocr", {"id": idx, "langs": c.inp.ocr_langs}, item["ocr"], f"local:{path.name}")
    faces = c.timed("faces", lambda: detect_faces(im))
    item["faces_detected"] = len(faces)
    item["brightness"] = _brightness(im)
    analysis = fit(blur_boxes(im, faces))      # the only pixels a model ever sees
    ap = c.out / f"{idx.lower()}_analysis.jpg"
    analysis.save(ap, quality=88)
    item["analysis_file"] = ap.name
    c.artifacts.append(str(ap))
    if source_url:
        from .post import reverse_search_links
        item["reverse_search"] = reverse_search_links(source_url)
    else:
        item["reverse_search"] = {"google_lens": "https://lens.google.com/", "yandex": "https://yandex.com/images/",
                                  "bing_visual_search": "https://www.bing.com/visualsearch", "tineye": "https://tineye.com/",
                                  "note": "upload the analysis copy (faces blurred) or the original yourself"}
    return item


def _video_item(c: _Ctx, path: Path, name: str, idx: str) -> dict[str, Any]:
    from .video import analyze_video
    kdir = c.out / f"{idx.lower()}_frames"
    rep = c.timed("video", lambda: analyze_video(path, kdir)).to_dict()
    public = c.inp.scene == "public"
    if rep.get("location") and not public:
        rep["location"] = {"present": True, "withheld": "the recording location is used only when the scene is declared public"}
    item: dict[str, Any] = {"id": idx, "kind": "video", "file": path.name, "original_name": name, "video": rep, "keyframes": []}
    item["source_ids"] = {"video": c.src("video_metadata", {"file": name, "id": idx}, rep, f"local:{path.name}", "video")}
    from .metadata import filename_clues
    item["filename"] = filename_clues(name)
    for k, kf in enumerate(rep.get("keyframes", [])[:6]):
        kp = Path(kf["file"])
        sub = _image_item(c, kp, f"{name}#t={kf.get('t_s')}", f"{idx}K{k + 1}", f"keyframe of {idx}")
        sub["t_s"] = kf.get("t_s")
        item["keyframes"].append(sub)
    return item


def _link_item(c: _Ctx, url: str, idx: str) -> dict[str, Any]:
    from .links import analyze as analyze_link
    from .social import analyze_post
    from .unfurl import unfurl
    item: dict[str, Any] = {"id": idx, "url": url, "host": _host(url), "source_ids": {}}
    u = unfurl(url).to_dict()
    item["unfurl"] = u
    item["source_ids"]["unfurl"] = c.src("unfurl", {"url": url}, u, "local:unfurl")
    if not c.inp.online:
        return item
    errs = (LookupError, FetchBlocked, ValueError, KeyError, OSError)
    try:
        lk = c.timed("link", lambda: analyze_link(url, True, c.f)).to_dict()
        item["link"] = lk
        item["source_ids"]["link"] = c.src("link_analysis", {"url": url}, lk, url, "link")
    except errs as e:
        c.warnings.append(f"{idx} link: {type(e).__name__}: {str(e)[:100]}")
    if re.search(r"\.(?:jpe?g|png|webp)(?:$|[?#])", urlsplit(url).path + ("?" if urlsplit(url).query else ""), re.I):
        # a direct link to an image: analyse the image itself (and keep the URL for reverse image search)
        from .post import _download_image
        try:
            item["_media"] = [(_download_image(url, c.f, c.out), url)]
            item["direct_image"] = True
        except errs as e:
            c.warnings.append(f"{idx} image download: {type(e).__name__}: {str(e)[:100]}")
        from .archive import archive_report
        try:
            ar = c.timed("archive", lambda: archive_report(url, c.f)).to_dict()
            item["archive"] = ar
            item["source_ids"]["archive"] = c.src("archive", {"url": url}, ar, "https://web.archive.org", "archive")
        except errs as e:
            c.warnings.append(f"{idx} archive: {type(e).__name__}: {str(e)[:100]}")
        return item
    soc = c.timed("social", lambda: analyze_post(url, c.f)).to_dict()
    item["social"] = soc
    if soc.get("platform"):
        item["source_ids"]["social"] = c.src("social_post", {"url": url}, soc, url, "social")
    if not soc.get("platform") or soc["platform"] in ("facebook", "linkedin", "instagram", "threads"):
        from .post import verify_post
        try:
            pr = c.timed("page", lambda: verify_post(url, [], c.inp.claimed_time, c.inp.claimed_place, c.f, c.out)).to_dict()
            item["page"] = {k: pr.get(k) for k in ("page", "archive", "reverse_search", "findings", "errors")}
            item["source_ids"]["page"] = c.src("page_metadata", {"url": url}, pr.get("page"), url, "page")
            if pr.get("archive"):
                item["source_ids"]["archive"] = c.src("archive", {"url": url}, pr["archive"], "https://web.archive.org", "archive")
            for m in pr.get("media", [])[:1]:
                if m.get("file") and Path(m["file"]).exists():
                    item.setdefault("_media", []).append((Path(m["file"]), pr["page"].get("image_url")))
        except errs as e:
            c.warnings.append(f"{idx} page: {type(e).__name__}: {str(e)[:100]}")
    else:
        from .archive import archive_report
        try:
            ar = c.timed("archive", lambda: archive_report(url, c.f)).to_dict()
            item["archive"] = ar
            item["source_ids"]["archive"] = c.src("archive", {"url": url}, ar, "https://web.archive.org", "archive")
        except errs as e:
            c.warnings.append(f"{idx} archive: {type(e).__name__}: {str(e)[:100]}")
        from .post import _download_image
        for m in soc.get("media", [])[:3]:
            try:
                p = _download_image(m["url"], c.f, c.out)
                item.setdefault("_media", []).append((p, m["url"]))
            except errs as e:
                c.warnings.append(f"{idx} post media: {type(e).__name__}: {str(e)[:80]}")
    return item


def _host_item(c: _Ctx, host: str, idx: str) -> dict[str, Any]:
    from .domain import domain_report
    from .infra import host_report
    item: dict[str, Any] = {"id": idx, "host": host, "source_ids": {}}
    errs = (LookupError, FetchBlocked, ValueError, KeyError, OSError)
    try:
        d = c.timed("domain", lambda: domain_report(host, c.f)).to_dict()
        item["domain"] = d
        item["source_ids"]["domain"] = c.src("domain_report", {"domain": host}, d, "rdap+dns+crt.sh", "domain")
    except errs as e:
        c.warnings.append(f"{idx} domain: {type(e).__name__}: {str(e)[:100]}")
    try:
        h = c.timed("infra", lambda: host_report(host, c.f, deep=c.inp.deep)).to_dict()
        item["infra"] = h
        item["source_ids"]["infra"] = c.src("host_report", {"host": host, "deep": c.inp.deep}, h, f"https://{host}/", "infra")
    except errs as e:
        c.warnings.append(f"{idx} infra: {type(e).__name__}: {str(e)[:100]}")
    return item


def _ip_item(c: _Ctx, ip: str, idx: str) -> dict[str, Any]:
    from .infra import ip_report
    d = c.timed("ip", lambda: ip_report(ip, c.f))
    return {"id": idx, "ip": ip, "report": d, "source_ids": {"ip": c.src("ip_report", {"ip": ip}, d, "rdap+internetdb", "ip")}}


def _iter_images(media: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in media:
        if m["kind"] == "image":
            out.append(m)
        out += m.get("keyframes", [])
    return out


# ---------------------------------------------------------------- location
def _location(c: _Ctx, rep: CaseReport, clueset: cl.ClueSet, allowed: bool) -> None:
    loc: dict[str, Any] = {"allowed": allowed, "candidates": [], "country_priors": [], "notes": []}
    rep.location = loc
    cands: list[Candidate] = []
    extra: list[cl.Clue] = []
    imgs = _iter_images(rep.media)
    # timezone offset from camera metadata -> countries (allowed even without location tools: it is coarse)
    for m in imgs:
        off = (m.get("metadata") or {}).get("utc_offset_minutes")
        t = next((x.get("utc") for x in (m.get("metadata") or {}).get("times", []) if x.get("utc")), None)
        if off is not None:
            when = dt.datetime.fromisoformat(t) if t else None
            tz = tz_offset_countries(int(off), when)
            sid = c.src("timezone_offset", {"offset_minutes": off, "id": m["id"]}, tz, "local:tzdata", "tz")
            loc.setdefault("timezone", []).append({**tz, "source_id": sid, "media": m["id"]})
            n = len(tz["countries"])
            if 0 < n <= 40:
                extra.append(cl.Clue("utc_offset", f"{off:+d} min", {x["country"]: 1.0 / n for x in tz["countries"]},
                                     f"camera UTC offset {off // 60:+d}:{abs(off) % 60:02d} ({n} countries use it then)", f"meta:{m['id']}",
                                     weight=2.0))
        for k, v in ((m.get("metadata") or {}).get("location_fields") or {}).items():
            if k.endswith(("CountryCode",)) and len(v) in (2, 3):
                cc = v.upper()[:2] if len(v) == 2 else {"DEU": "DE", "USA": "US", "GBR": "GB", "FRA": "FR", "IND": "IN", "UKR": "UA",
                                                          "RUS": "RU", "ITA": "IT", "ESP": "ES", "CHN": "CN", "JPN": "JP"}.get(v.upper())
                if cc:
                    extra.append(cl.Clue("iptc_country", cc, {cc: 1.0}, f"{k} = {v}", f"meta:{m['id']}", weight=3.0))
    priors = cl.country_scores(clueset.clues + extra)
    loc["country_priors"] = priors
    loc["source_ids"] = {"priors": c.src("country_priors", {}, priors, "local:clues", "clues")}
    if not allowed:
        loc["notes"].append("Location search is locked: media is present and the scene is not declared public. "
                            "Country-level priors from text and metadata are shown; no place search or GPS was used.")
        return
    gaz = c.gaz
    strong = [p["country"] for p in priors if p["share"] >= 0.25][:3]
    when = _best_time(rep)
    # 1. GPS from photos and videos
    for m in imgs:
        g = (m.get("metadata") or {}).get("gps") or {}
        if "lat" in g:
            area = {}
            if gaz and c.inp.online:
                try:
                    area = gaz.reverse_area(g["lat"], g["lon"])
                except (LookupError, FetchBlocked, ValueError) as e:
                    c.warnings.append(f"reverse geocode: {type(e).__name__}")
            la, lo = (round(g["lat"], 3), round(g["lon"], 3)) if c.inp.hide_addresses else (g["lat"], g["lon"])
            sid = m["source_ids"]["metadata"]
            cands.append(Candidate(la, lo, max(float(g.get("h_positioning_error_m") or 30.0), 1000.0 if c.inp.hide_addresses else 15.0),
                                   area.get("label") or f"GPS in {m['id']}", "gps", area.get("country_code"),
                                   evidence=[{"kind": "gps", "detail": f"embedded GPS in {m['id']}" +
                                              (f", camera heading {g['img_direction_deg']}°" if g.get("img_direction_deg") is not None else ""),
                                              "source_id": sid}]))
    for m in rep.media:
        vl = (m.get("video") or {}).get("location") or {}
        if "lat" in vl:
            cands.append(Candidate(vl["lat"], vl["lon"], float(vl.get("accuracy_m") or 50.0), f"recording location of {m['id']}",
                                   "video_gps", evidence=[{"kind": "video_gps", "detail": "QuickTime/MP4 location tag",
                                                           "source_id": m["source_ids"]["video"]}]))
    # 2. coordinates and plus codes written in text
    for k in clueset.clues:
        if k.lat is not None and k.lon is not None:
            cands.append(Candidate(k.lat, k.lon, 30.0 if k.kind == "plus_code" else 100.0, f"{k.kind}: {k.value}", k.kind,
                                   evidence=[{"kind": k.kind, "detail": f"{k.detail} ({k.origin})", "source_id": loc["source_ids"]["priors"]}]))
    if not (gaz and c.inp.online):
        loc["notes"].append("offline: no gazetteer search")
    else:
        queries: list[tuple[str, str, str]] = []   # (query, kind, origin)
        for m in imgs:
            lf = (m.get("metadata") or {}).get("location_fields") or {}
            city = next((v for k, v in lf.items() if k.endswith(("City", "Sub-location", "Sublocation", "Location"))), None)
            country = next((v for k, v in lf.items() if k.endswith(("Country", "CountryName"))), None)
            if city:
                queries.append((", ".join(x for x in (city, country) if x), "iptc", m["id"]))
        for k in clueset.clues:
            if k.kind == "postcode" and k.query:
                queries.append((k.query, "postcode", k.origin))
        names = [nm for nm in clueset.names if nm["score"] >= 1.6][:6]
        for nm in names:
            # names from captions and post text are claims to test, not independent evidence
            claimish = nm["origin"] == "caption" or nm["origin"].startswith(("post:", "page:"))
            queries.append((nm["query"], "caption_place" if claimish else "gazetteer_street" if nm["street"] else "gazetteer", nm["origin"]))
        for q, kind, origin in queries[:10]:
            try:
                hits = gaz.search(q, strong or None, limit=4)
                if not hits and strong:
                    hits = gaz.search(q, None, limit=3)
            except (LookupError, FetchBlocked, ValueError) as e:
                c.warnings.append(f"gazetteer '{q[:30]}': {type(e).__name__}")
                continue
            sid = c.src("gazetteer_search", {"query": q, "countries": strong}, [h.to_dict() for h in hits],
                        "https://nominatim.openstreetmap.org/search", "gazetteer")
            for h in hits[:3]:
                # a company/shop/brand match locates the business, not the photo (a logo, poster or product)
                brandish = geo.is_commercial(h.kind)
                ck = "brand" if brandish else kind
                detail = (f"'{q}' from {origin} matched {h.kind} — this locates a business/brand of that name, "
                          "NOT necessarily where the photo was taken" if brandish
                          else f"'{q}' from {origin} matched {h.kind}")
                cands.append(Candidate(h.lat, h.lon, radius_for(h), f"{h.name} ({h.area})"[:160], ck, h.country_code,
                                       evidence=[{"kind": ck, "detail": detail, "source_id": sid, "query": q.casefold()}]))
        if len(names) >= 2:
            try:
                pairs = pair_search(gaz, [n["query"] for n in names[:3]], strong or None, 300)
                sid = c.src("gazetteer_pairs", {"names": [n["query"] for n in names[:3]], "within_m": 300}, pairs,
                            "https://nominatim.openstreetmap.org/search", "gazetteer")
                for p in pairs[:4]:
                    cands.append(Candidate(p["lat"], p["lon"], max(150.0, p["distance_m"]), f"{p['names'][0]} near {p['names'][1]}",
                                           "cooccurrence", p.get("country_code"),
                                           evidence=[{"kind": "cooccurrence", "detail": f"'{p['names'][0]}' and '{p['names'][1]}' are "
                                                                                        f"{p['distance_m']} m apart", "source_id": sid}]))
                if not pairs and c.ovp and strong and priors[0]["share"] >= 0.6:
                    distinct = [n["query"] for n in names if len(n["query"]) >= 6][:2]
                    if len(distinct) == 2:
                        ov = c.ovp.cooccurrence(distinct, 200, country=strong[0])
                        sid = c.src("overpass_cooccurrence", {"names": distinct, "country": strong[0]}, ov, "overpass", "overpass")
                        for mm in ov["matches"][:4]:
                            cands.append(Candidate(mm["lat"], mm["lon"], 200.0, f"{distinct[0]} near {distinct[1]}", "cooccurrence", strong[0],
                                                   evidence=[{"kind": "cooccurrence", "detail": "OSM features with both names within 200 m",
                                                              "source_id": sid}]))
            except (LookupError, FetchBlocked, ValueError) as e:
                c.warnings.append(f"co-occurrence: {type(e).__name__}: {str(e)[:80]}")
        if c.inp.claimed_place:
            try:
                hits = gaz.search(c.inp.claimed_place, None, limit=1)
                sid = c.src("gazetteer_search", {"query": c.inp.claimed_place, "claimed": True}, [h.to_dict() for h in hits],
                            "https://nominatim.openstreetmap.org/search", "claimed")
                for h in hits:
                    cands.append(Candidate(h.lat, h.lon, radius_for(h), f"claimed: {c.inp.claimed_place}", "claimed", h.country_code,
                                           evidence=[{"kind": "claimed", "detail": "place given by the analyst/claim", "source_id": sid}]))
            except (LookupError, FetchBlocked, ValueError) as e:
                c.warnings.append(f"claimed place: {type(e).__name__}")
        # country-level fallbacks for the map
        if not [x for x in cands if x.kind not in ("claimed",)] and priors:
            for p in priors[:2]:
                try:
                    hits = gaz.search(p["name"], [p["country"]], limit=1)
                except (LookupError, FetchBlocked, ValueError):
                    continue
                for h in hits:
                    cands.append(Candidate(h.lat, h.lon, radius_for(h), p["name"], "country", p["country"],
                                           evidence=[{"kind": "country", "detail": "; ".join(p["evidence"][:2]) or "country prior",
                                                      "source_id": loc["source_ids"]["priors"]}]))
    band = None
    if c.inp.shadow and c.inp.shadow.get("utc") and c.inp.shadow.get("elevation_deg"):
        try:
            t = dt.datetime.fromisoformat(str(c.inp.shadow["utc"]).replace("Z", "+00:00"))
            band = sun_band(t, float(c.inp.shadow["elevation_deg"]), float(c.inp.shadow.get("tol_deg", 1.5)),
                            c.inp.shadow.get("shadow_azimuth_deg"))
            loc["sun_band"] = band
            loc["source_ids"]["sun_band"] = c.src("sun_band", c.inp.shadow, {k: band[k] for k in ("subsolar", "radius_km", "elevation_deg")},
                                                  "local:solar", "sun")
        except (ValueError, TypeError) as e:
            c.warnings.append(f"sun band: {e}")
    ranked = rank_candidates(cands, priors, when, band)
    loc["candidates"] = [x.to_dict() for x in ranked]
    loc["claimed_check"] = claimed_vs(ranked)
    loc["source_ids"]["fusion"] = c.src("location_fusion", {"n_inputs": len(cands)}, loc["candidates"], "local:geo_fusion", "geo_fusion")
    # Is any candidate actually trustworthy? A trustworthy lead is hard evidence (GPS, coordinates, a plus
    # code, an IPTC/postcode field) or a name that is corroborated (a second clue nearby, or a strong country
    # prior). A lone gazetteer or brand match on one OCR'd word is NOT: it can land anywhere on Earth.
    reals = [x for x in ranked if x.kind not in ("claimed", "country")]
    HARD = {"gps", "video_gps", "coordinates", "plus_code", "iptc", "postcode", "cooccurrence", "feature_search", "page_geo"}
    strong_prior = bool(priors) and priors[0]["score"] >= 2.0
    trustworthy = any(x.kind in HARD or any(e.get("kind") == "nearby_support" for e in x.evidence) for x in reals)
    loc["determined"] = bool(trustworthy or strong_prior or any(x.kind in HARD for x in reals))
    if reals and not loc["determined"]:
        lead = reals[0]
        brandish = lead.kind == "brand"
        loc["notes"].append(
            f"Location undetermined. The only lead is the name '{lead.label.split(' (')[0]}'"
            + (" — a business/brand/product name, which appears wherever that brand does (a logo, poster, sign or "
               "product), not where the photo was taken." if brandish else
               ", matched in the gazetteer but with nothing to corroborate it.")
            + " There is no GPS, no coordinates, no second clue pointing to the same place, and no country indicator. "
              "The candidates below are leads to check by hand, not an answer. A vision model reading the scene "
              "(architecture, script on signs, vegetation, vehicles) would help.")
    elif not ranked:
        loc["determined"] = False
        loc["notes"].append("No place-level candidate: no GPS, no coordinates, and no searchable names were found. "
                            "A vision model (or a human) reading the scene is needed.")


# ---------------------------------------------------------------- time
def _parse_any(s: Any) -> dt.datetime | None:
    if not s:
        return None
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        try:
            t = dt.datetime.strptime(str(s)[:19], "%Y:%m:%d %H:%M:%S")
        except ValueError:
            return None
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


def _best_time(rep: CaseReport) -> dt.datetime | None:
    for m in _iter_images(rep.media):
        for t in (m.get("metadata") or {}).get("times", []):
            if t.get("utc") and t["source"] in ("EXIF DateTimeOriginal", "EXIF GPS time"):
                return _parse_any(t["utc"])
    return None


def _timeline(c: _Ctx, rep: CaseReport) -> None:
    ev: list[dict[str, Any]] = []
    for m in _iter_images(rep.media):
        for t in (m.get("metadata") or {}).get("times", []):
            ev.append({"utc": t.get("utc"), "local": t.get("local"), "what": f"{m['id']}: {t['source']} ({t.get('label', '')})",
                       "kind": "capture" if "Original" in t["source"] or "GPS" in t["source"] else "file",
                       "source_id": m["source_ids"]["metadata"]})
    for m in rep.media:
        v = m.get("video") or {}
        if v.get("creation_time_utc"):
            ev.append({"utc": v["creation_time_utc"], "what": f"{m['id']}: video creation_time", "kind": "capture",
                       "source_id": m["source_ids"]["video"]})
    for lk in rep.links:
        s = lk.get("social") or {}
        sid = lk["source_ids"].get("social") or lk["source_ids"].get("page")
        if s.get("id_time_utc"):
            ev.append({"utc": s["id_time_utc"], "what": f"{lk['id']}: post time decoded from the ID ({s.get('id_time_note')})",
                       "kind": "posted", "source_id": sid})
        md = s.get("metadata") or {}
        for key in ("created_at", "created_utc", "upload_date"):
            if md.get(key):
                ev.append({"utc": str(md[key]), "what": f"{lk['id']}: platform says {key.replace('_', ' ')}", "kind": "posted", "source_id": sid})
        page = (lk.get("page") or {}).get("page") or {}
        if page.get("published_time"):
            ev.append({"utc": page["published_time"], "what": f"{lk['id']}: page published_time", "kind": "posted", "source_id": sid})
        arc = lk.get("archive") or (lk.get("page") or {}).get("archive") or {}
        first = (arc.get("timeline") or {}).get("first_seen") or arc.get("first_seen")
        if first:
            ev.append({"utc": first, "what": f"{lk['id']}: first archived (Wayback)", "kind": "archived",
                       "source_id": lk["source_ids"].get("archive")})
        for ts in (lk.get("unfurl") or {}).get("timestamps", [])[:3]:
            ev.append({"utc": ts["utc"], "what": f"{lk['id']}: {ts['kind']} in the URL ({ts['where']})", "kind": "url",
                       "source_id": lk["source_ids"]["unfurl"]})
    if c.inp.claimed_time:
        ev.append({"utc": c.inp.claimed_time, "what": "claimed time", "kind": "claimed", "source_id": None})
    for e in ev:
        t = _parse_any(e.get("utc"))
        e["utc"] = t.isoformat() if t else None
    ev.sort(key=lambda e: e["utc"] or "9999")
    findings = []
    caps = [t for e in ev if e["kind"] == "capture" and (t := _parse_any(e["utc"])) is not None]
    posts = [t for e in ev if e["kind"] in ("posted", "archived") and (t := _parse_any(e["utc"])) is not None]
    claimed = _parse_any(c.inp.claimed_time)
    if caps and posts and max(caps) > min(posts) + dt.timedelta(hours=1):
        findings.append({"severity": "high", "detail": "a capture time is later than the earliest post/archive time: the metadata "
                                                       "or the claimed origin is wrong"})
    if claimed and posts and min(posts) < claimed - dt.timedelta(days=1):
        findings.append({"severity": "high", "detail": f"the content existed online {(claimed - min(posts)).days} day(s) before the "
                                                       "claimed time: likely recycled"})
    if claimed and caps and abs((min(caps) - claimed).total_seconds()) > 86400 * 2:
        findings.append({"severity": "medium", "detail": "camera capture time differs from the claimed time by more than two days "
                                                         "(camera clocks can be wrong; compare with other evidence)"})
    rep.time = {"events": ev, "findings": findings}


# ---------------------------------------------------------------- authenticity, findings, leads
def _authenticity(rep: CaseReport) -> None:
    out = []
    for m in _iter_images(rep.media):
        for fnd in (m.get("metadata") or {}).get("findings", []):
            out.append({**fnd, "media": m["id"], "source_id": m["source_ids"]["metadata"]})
        p = m.get("provenance") or {}
        if p.get("c2pa_present"):
            out.append({"severity": "info" if p.get("c2pa_validated") else "medium", "media": m["id"],
                        "detail": f"C2PA content credentials present (validated: {p.get('c2pa_validated')}, signer trusted: "
                                  f"{p.get('c2pa_signer_trusted')})", "source_id": m["source_ids"].get("provenance")})
        if p.get("digital_source_type"):
            out.append({"severity": "high" if "trained" in str(p.get("digital_source_type")) else "info", "media": m["id"],
                        "detail": f"declared digital source: {p.get('digital_source_meaning') or p.get('digital_source_type')}",
                        "source_id": m["source_ids"].get("provenance")})
        for g in p.get("generator_fingerprints", []):
            out.append({"severity": "high", "media": m["id"], "detail": f"AI generator fingerprint: {g}", "source_id": m["source_ids"].get("provenance")})
        ela = ((m.get("forensics") or {}).get("ela") or {})
        if ela.get("pattern") == "localized":
            out.append({"severity": "medium", "media": m["id"], "detail": "ELA: one compact region has a different compression history "
                                                                          "(possible splice; text and sharp edges also do this)",
                        "source_id": m["source_ids"].get("forensics")})
    for m in rep.media:
        for fnd in (m.get("video") or {}).get("findings", []):
            out.append({**fnd, "media": m["id"], "source_id": m["source_ids"]["video"]})
    rep.authenticity = out


def _leads(rep: CaseReport) -> None:
    leads: dict[str, Any] = {"reverse_image_search": {}, "maps": {}, "infrastructure": {}, "archives": {}}
    for m in _iter_images(rep.media):
        leads["reverse_image_search"][m["id"]] = m.get("reverse_search", {})
    for k, cnd in enumerate((rep.location.get("candidates") or [])[:3]):
        if cnd.get("links"):
            leads["maps"][f"candidate {k + 1}: {cnd['label'][:60]}"] = cnd["links"]
    for h in rep.hosts:
        leads["infrastructure"][h["host"]] = (h.get("infra") or {}).get("links", {})
    for lk in rep.links:
        leads["archives"][lk["url"][:80]] = (lk.get("social") or {}).get("links", {})
    rep.leads = leads


def _findings(rep: CaseReport) -> None:
    F = rep.findings
    cands = rep.location.get("candidates") or []
    top = next((x for x in cands if x["kind"] not in ("claimed", "country")), None)
    if top and rep.location.get("determined"):
        F.append({"area": "location", "detail": f"best location candidate: {top['label']} (±{top['radius_m'] / 1000:.1f} km, "
                                                f"from {', '.join(sorted({e.get('kind', '') for e in top['evidence']}))})",
                  "source_id": rep.location.get("source_ids", {}).get("fusion")})
    elif top:
        F.append({"area": "location", "detail": f"location undetermined — only a weak, uncorroborated lead ({top['label']}); "
                                                "see the location notes. Not a reliable answer.",
                  "source_id": rep.location.get("source_ids", {}).get("fusion")})
    pri = rep.location.get("country_priors") or []
    if pri and pri[0]["score"] >= 2.0:
        F.append({"area": "location", "detail": f"text and metadata clues point to {pri[0]['name']} ({pri[0]['share']:.0%} of the clue weight)"
                                                + (f", then {pri[1]['name']}" if len(pri) > 1 else ""),
                  "source_id": rep.location.get("source_ids", {}).get("priors")})
    elif pri:
        F.append({"area": "location", "detail": f"only a weak country clue ({pri[0]['name']}: {'; '.join(pri[0]['evidence'][:1])})",
                  "source_id": rep.location.get("source_ids", {}).get("priors")})
    for f in rep.time.get("findings", []):
        F.append({"area": "time", **f})
    for a in rep.authenticity:
        if a.get("severity") in ("high", "medium"):
            F.append({"area": "authenticity", "detail": f"{a.get('media')}: {a['detail']}", "source_id": a.get("source_id")})
    for h in rep.hosts:
        for s in (h.get("domain") or {}).get("signals", []):
            F.append({"area": "infrastructure", "detail": f"{h['host']}: {s}", "source_id": h["source_ids"].get("domain")})
        for s in (h.get("infra") or {}).get("findings", []):
            if s["severity"] in ("high", "medium"):
                F.append({"area": "infrastructure", "detail": f"{h['host']}: {s['detail']}", "source_id": h["source_ids"].get("infra")})
    for lk in rep.links:
        risk = (lk.get("link") or {}).get("risk")
        if risk in ("high", "medium"):
            F.append({"area": "link", "detail": f"{lk['url'][:60]}: phishing/deception risk {risk}", "source_id": lk["source_ids"].get("link")})
        for f in (lk.get("social") or {}).get("findings", []):
            if f["severity"] != "info":
                F.append({"area": "post", "detail": f"{lk['url'][:60]}: {f['detail']}", "source_id": lk["source_ids"].get("social")})
        if (lk.get("unfurl") or {}).get("sharer_ids"):
            F.append({"area": "privacy", "detail": f"{lk['url'][:60]}: carries a share ID that identifies whoever shared it; strip it before "
                                                   "re-sharing", "source_id": lk["source_ids"].get("unfurl")})


def run_case(inp: CaseInput, out_dir: str | Path = "data/runtime/cases", fetcher: SafeFetcher | None = None,
             gazetteer: Gazetteer | None = None, overpass: Overpass | None = None, signing_key: Any = None,
             max_workers: int = 6) -> CaseReport:
    t0 = time.time()
    if inp.scene not in SCENES:
        raise ValueError(f"scene must be one of {SCENES}")
    parsed = classify_text(inp.text)
    seed = json.dumps([inp.text, [str(p) for p, _ in inp.files], inp.claimed_place, inp.claimed_time, time.time()])
    case_id = "CASE-" + hashlib.sha256(seed.encode()).hexdigest()[:10]
    out = Path(out_dir) / case_id
    out.mkdir(parents=True, exist_ok=True)
    f = fetcher or SafeFetcher(timeout_s=12.0)
    cache = Path(out_dir) / "_geocache.json"
    gaz = gazetteer if gazetteer is not None else (Gazetteer(f, cache, inp.hide_addresses) if inp.online else None)
    ovp = overpass if overpass is not None else (Overpass(f, hide_addresses=inp.hide_addresses) if inp.online else None)
    c = _Ctx(inp, out, f, gaz, ovp)
    scene_info: dict[str, Any] = {"declared": inp.scene, "media_present": bool(inp.files)}
    rep = CaseReport(case_id, dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                     {"text": inp.text[:2000], "files": [n for _, n in inp.files], "urls": parsed["urls"], "domains": parsed["domains"],
                      "ips": parsed["ips"], "claimed_place": inp.claimed_place, "claimed_time": inp.claimed_time,
                      "hide_addresses": inp.hide_addresses, "deep": inp.deep, "online": inp.online}, scene_info)
    c.src("case_input", {"scene": inp.scene}, rep.inputs, "analyst", "input")

    # media, links, hosts and IPs in parallel
    hosts = list(dict.fromkeys(parsed["domains"] + [_host(u) for u in parsed["urls"] if not _is_platform(_host(u))]))[:6]
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        mfuts = []
        for i, (p, name) in enumerate(inp.files[:8], 1):
            kind = _sniff(p)
            if kind == "image":
                mfuts.append(ex.submit(_image_item, c, p, name, f"M{i}", "upload"))
            elif kind == "video":
                mfuts.append(ex.submit(_video_item, c, p, name, f"M{i}"))
            else:
                c.warnings.append(f"{name}: unsupported file type ({'HEIC: convert to JPEG first' if kind == 'heic' else kind})")
        lfuts = [ex.submit(_link_item, c, u, f"L{i}") for i, u in enumerate(parsed["urls"], 1)]
        hfuts = [ex.submit(_host_item, c, h, f"H{i}") for i, h in enumerate(hosts, 1)] if inp.online else []
        ifuts = [ex.submit(_ip_item, c, ip, f"I{i}") for i, ip in enumerate(parsed["ips"], 1)] if inp.online else []
        for group, futs in (("media", mfuts), ("links", lfuts), ("hosts", hfuts), ("ips", ifuts)):
            for fu in futs:
                try:
                    getattr(rep, group).append(fu.result(timeout=240))
                except Exception as e:  # noqa: BLE001 - one bad input must not sink the case
                    c.warnings.append(f"{group}: {type(e).__name__}: {str(e)[:160]}")
    # images found inside posts and pages become media too
    n = len(rep.media)
    for lk in rep.links:
        for p, url in lk.pop("_media", [])[:3]:
            n += 1
            try:
                rep.media.append(_image_item(c, p, Path(urlsplit(url or "").path).name or p.name, f"M{n}", f"image from {lk['id']}", url))
            except Exception as e:  # noqa: BLE001
                c.warnings.append(f"post image: {type(e).__name__}: {str(e)[:100]}")
    media_present = bool(rep.media)
    allowed = (inp.scene == "public") or not media_present
    scene_info.update({"media_present": media_present, "location_tools": "unlocked" if allowed else "locked",
                       "why": ("scene declared public" if inp.scene == "public" else
                               "no media: location comes from text and links only" if not media_present else
                               "private scene: privacy audit only" if inp.scene == "private" else
                               "scene not declared: declare it public to use GPS and place search")})
    # text clues from every text we have
    texts: list[tuple[str, str]] = []
    ocr_lines: list[tuple[str, float, str]] = []
    if parsed["free_text"]:
        texts.append(("caption", parsed["free_text"]))
    for m in _iter_images(rep.media):
        o = m.get("ocr") or {}
        if o.get("text"):
            texts.append((f"ocr:{m['id']}", o["text"]))
            ocr_lines += [(ln["text"], float(ln["conf"]), f"ocr:{m['id']}") for ln in o.get("lines", [])]
        md = m.get("metadata") or {}
        meta_txt = " ".join(str(v) for k, v in {**(md.get("iptc") or {}), **(md.get("xmp") or {})}.items()
                            if k in ("Caption", "Headline", "description", "title", "City", "Sub-location", "Location") and isinstance(v, str))
        if meta_txt.strip():
            texts.append((f"meta:{m['id']}", meta_txt))
    for lk in rep.links:
        s = (lk.get("social") or {}).get("metadata") or {}
        post_txt = " ".join(str(s.get(k) or "") for k in ("text", "title", "description"))
        page = (lk.get("page") or {}).get("page") or {}
        page_txt = " ".join(str(page.get(k) or "") for k in ("title", "description"))
        if post_txt.strip():
            texts.append((f"post:{lk['id']}", post_txt[:4000]))
        if page_txt.strip():
            texts.append((f"page:{lk['id']}", page_txt[:2000]))
    clueset = cl.extract(texts, ocr_lines)
    rep.text = clueset.to_dict()
    rep.text["source_id"] = c.src("text_clues", {"origins": [o for o, _ in texts]}, rep.text, "local:clues", "clues")
    c.timed("location", lambda: _location(c, rep, clueset, allowed))
    _timeline(c, rep)
    _authenticity(rep)
    _leads(rep)
    _findings(rep)
    if inp.scene == "private":
        rep.privacy_audit = _privacy_audit(rep)
    rep.sources = {k: v.to_dict() for k, v in c.graph.sources.items()}
    rep.evidence_chain_head = c.graph.head
    rep.warnings = c.warnings
    rep.timings = {**c.timings, "total": round(time.time() - t0, 2)}
    rep.artifacts = sorted(set(c.artifacts))
    d = rep.to_dict()
    if signing_key is not None:
        from ..agent.integrity import sign_report
        d = sign_report(d, signing_key)
        rep.signed_at, rep.signature = d.get("signed_at"), d.get("signature")
    (out / "case.json").write_text(json.dumps(d, default=str))
    return rep


def _privacy_audit(rep: CaseReport) -> list[str]:
    out = []
    for m in _iter_images(rep.media):
        if m.get("faces_detected"):
            out.append(f"{m['id']}: {m['faces_detected']} face(s) visible; blur them before sharing")
        g = (m.get("metadata") or {}).get("gps") or {}
        if g.get("present") or "lat" in g:
            out.append(f"{m['id']}: the file contains GPS coordinates; strip them before sharing")
        if m.get("ocr", {}).get("lines"):
            out.append(f"{m['id']}: readable text in the image ({len(m['ocr']['lines'])} line(s)), e.g. names, screens or documents; review "
                       "and redact")
        if (m.get("metadata") or {}).get("withheld"):
            out.append(f"{m['id']}: personal metadata fields present ({', '.join(m['metadata']['withheld'][:4])}); strip before sharing")
    return out or ["nothing obviously identifying was detected automatically; review the image yourself"]


def nearest(cands: list[dict[str, Any]], lat: float, lon: float) -> dict[str, Any] | None:
    best = min(cands, key=lambda x: haversine_m((lat, lon), (x["lat"], x["lon"])), default=None)
    return best


__all__ = ["CaseInput", "CaseReport", "classify_text", "run_case", "parse_offset"]

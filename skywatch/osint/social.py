"""Public social-media posts: when was it posted, what does it contain (#57).

Two layers:

1. **Offline ID decoding.** Many platforms put the creation time inside the post ID, so the date
   can be checked even when the post is deleted or behind a login:
   X/Twitter, Discord, LinkedIn (snowflakes), Mastodon (48-bit ms IDs), TikTok (seconds in the
   high 32 bits), Instagram and Threads (shortcode -> media ID -> ms since 2011-08-24),
   Bluesky (TID record keys: microseconds since 1970).
2. **Public metadata, no login**: oEmbed (X, YouTube, TikTok), Bluesky's public AppView, the
   Mastodon public status API, Reddit's .json view, Telegram public-channel embeds, and the
   YouTube watch page's upload date. Through the SSRF-safe fetcher only.

Privacy: author, handle, display-name and account fields are dropped from every response and
profile links are never followed. This verifies a post's content and time, not who wrote it.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from .fetch import SafeFetcher

TWITTER_EPOCH_MS = 1288834974657
DISCORD_EPOCH_MS = 1420070400000
INSTAGRAM_EPOCH_MS = 1314220021721
IG_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
TID_ALPHABET = "234567abcdefghijklmnopqrstuvwxyz"


def _iso_ms(ms: float) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.UTC).isoformat(timespec="milliseconds")


def _plausible(ms: float) -> bool:
    return dt.datetime(2006, 1, 1, tzinfo=dt.UTC).timestamp() * 1000 <= ms <= (dt.datetime.now(dt.UTC).timestamp() + 86400 * 2) * 1000


def snowflake_ms(i: int, epoch_ms: int) -> float:
    return (i >> 22) + epoch_ms


def instagram_media_id(shortcode: str) -> int:
    n = 0
    for ch in shortcode[:11]:   # longer shortcodes carry a suffix that is not part of the ID
        n = n * 64 + IG_ALPHABET.index(ch)
    return n


def instagram_ms(shortcode: str) -> float:
    return (instagram_media_id(shortcode) >> 23) + INSTAGRAM_EPOCH_MS


def tid_us(tid: str) -> int:
    n = 0
    for ch in tid:
        n = n * 32 + TID_ALPHABET.index(ch)
    return n >> 10      # low 10 bits are a clock id


def tiktok_s(i: int) -> int:
    return i >> 32


def mastodon_ms(i: int) -> float:
    return i >> 16


PLATFORMS: list[tuple[str, re.Pattern[str]]] = [
    ("x", re.compile(r"^(?:www\.|mobile\.)?(?:twitter|x)\.com/[^/]+/status(?:es)?/(\d{6,20})", re.I)),
    ("x", re.compile(r"^(?:www\.)?(?:twitter|x)\.com/i/(?:web/)?status/(\d{6,20})", re.I)),
    ("instagram", re.compile(r"^(?:www\.)?instagram\.com/(?:[^/]+/)?(?:p|reel|reels|tv)/([A-Za-z0-9_-]{8,40})", re.I)),
    ("threads", re.compile(r"^(?:www\.)?threads\.(?:net|com)/@[^/]+/post/([A-Za-z0-9_-]{8,40})", re.I)),
    ("tiktok", re.compile(r"^(?:www\.|m\.)?tiktok\.com/@[^/]+/(?:video|photo)/(\d{15,22})", re.I)),
    ("bluesky", re.compile(r"^bsky\.app/profile/([^/]+)/post/([a-z2-7]{13})", re.I)),
    ("youtube", re.compile(r"^(?:www\.|m\.)?youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|live/|embed/)([A-Za-z0-9_-]{11})", re.I)),
    ("youtube", re.compile(r"^youtu\.be/([A-Za-z0-9_-]{11})", re.I)),
    ("reddit", re.compile(r"^(?:www\.|old\.|new\.)?reddit\.com/r/[^/]+/comments/([a-z0-9]{4,12})", re.I)),
    ("telegram", re.compile(r"^(?:t|telegram)\.me/(?:s/)?([A-Za-z0-9_]{4,40})/(\d{1,9})", re.I)),
    ("discord", re.compile(r"^(?:www\.|ptb\.|canary\.)?discord(?:app)?\.com/channels/(?:\d+|@me)/(\d{15,22})/(\d{15,22})", re.I)),
    ("linkedin", re.compile(r"^(?:www\.)?linkedin\.com/.*?(?:activity[:-]|ugcPost[:-]|share[:-])(\d{18,20})", re.I)),
    ("facebook", re.compile(r"^(?:www\.|m\.|web\.)?facebook\.com/", re.I)),
    ("mastodon", re.compile(r"^([a-z0-9.-]+\.[a-z]{2,})/@[A-Za-z0-9_]+(?:@[a-z0-9.-]+)?/(\d{15,20})$", re.I)),
]


@dataclass
class SocialReport:
    url: str
    platform: str | None = None
    post_id: str | None = None
    id_time_utc: str | None = None
    id_time_note: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    media: list[dict[str, str]] = field(default_factory=list)       # image/thumbnail URLs to analyse
    links: dict[str, str] = field(default_factory=dict)            # archive and hand-off links
    findings: list[dict[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    privacy_note: str = "Author and account fields are not collected; profile links are not followed."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def identify(url: str) -> tuple[str | None, list[str]]:
    u = url.strip()
    u = re.sub(r"^[a-z]+://", "", u, flags=re.I)
    for name, pat in PLATFORMS:
        m = pat.match(u)
        if m:
            return name, list(m.groups())
    return None, []


def decode_time(platform: str, groups: list[str]) -> tuple[str | None, str]:
    try:
        if platform == "x":
            ms = snowflake_ms(int(groups[0]), TWITTER_EPOCH_MS)
            if int(groups[0]) < 30_000_000_000:
                return None, "pre-2010 sequential ID: no time inside"
            return (_iso_ms(ms), "X/Twitter snowflake ID") if _plausible(ms) else (None, "ID out of range")
        if platform == "discord":
            ms = snowflake_ms(int(groups[1]), DISCORD_EPOCH_MS)
            return (_iso_ms(ms), "Discord snowflake (message ID)") if _plausible(ms) else (None, "ID out of range")
        if platform == "linkedin":
            ms = int(groups[0]) >> 22
            return (_iso_ms(ms), "LinkedIn activity ID (first 41 bits = unix ms)") if _plausible(ms) else (None, "ID out of range")
        if platform in ("instagram", "threads"):
            ms = instagram_ms(groups[0])
            return (_iso_ms(ms), f"{platform.title()} shortcode -> media ID") if _plausible(ms) else (None, "shortcode out of range")
        if platform == "tiktok":
            s = tiktok_s(int(groups[0]))
            return (_iso_ms(s * 1000), "TikTok ID (high 32 bits = unix seconds)") if _plausible(s * 1000) else (None, "ID out of range")
        if platform == "bluesky":
            us = tid_us(groups[1])
            return (_iso_ms(us / 1000), "Bluesky TID record key (set by the posting app; usually the post time)") \
                if _plausible(us / 1000) else (None, "record key out of range")
        if platform == "mastodon":
            ms = mastodon_ms(int(groups[1]))
            return (_iso_ms(ms), "Mastodon status ID (48-bit ms timestamp)") if _plausible(ms) else (None, "ID out of range")
    except (ValueError, IndexError):
        return None, "unparseable ID"
    return None, "no time encoded in this platform's IDs"


def _strip_tags(s: str) -> str:
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"[ \t]+", " ", html.unescape(s)).strip()


def _json(f: SafeFetcher, url: str) -> Any:
    r = f.get(url, accept="application/json")
    if r.status != 200:
        raise LookupError(f"HTTP {r.status} from {urlsplit(url).netloc}")
    return json.loads(r.body)


def _x(rep: SocialReport, url: str, f: SafeFetcher) -> None:
    d = _json(f, f"https://publish.twitter.com/oembed?url={quote(url, safe='')}&omit_script=1&dnt=true")
    h = d.get("html", "")
    body = re.search(r"<p[^>]*>(.*?)</p>", h, re.S)
    when = re.findall(r">([A-Z][a-z]+ \d{1,2}, \d{4})</a>", h)
    rep.metadata.update({"text": _strip_tags(body.group(1))[:2000] if body else None, "date_shown": when[-1] if when else None,
                         "source": "publish.twitter.com oEmbed"})
    if "pic.twitter.com" in h or "pic.x.com" in h:
        rep.metadata["has_media"] = True


def _youtube(rep: SocialReport, vid: str, f: SafeFetcher) -> None:
    d = _json(f, f"https://www.youtube.com/oembed?url={quote('https://www.youtube.com/watch?v=' + vid, safe='')}&format=json")
    rep.metadata.update({"title": d.get("title"), "source": "YouTube oEmbed"})
    rep.media.append({"kind": "thumbnail", "url": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"})
    try:
        page = f.variant(max_bytes=3_000_000).get(f"https://www.youtube.com/watch?v={vid}", accept="text/html")
        txt = page.body.decode("utf-8", errors="replace")
        for key in ("uploadDate", "datePublished", "publishDate"):
            m = re.search(rf'"{key}"\s*:\s*"([^"]+)"', txt) or re.search(rf'itemprop="{key}"\s+content="([^"]+)"', txt)
            if m:
                rep.metadata["upload_date"] = m.group(1)
                break
        m = re.search(r'"shortDescription"\s*:\s*"((?:[^"\\]|\\.){0,3000})"', txt)
        if m:
            rep.metadata["description"] = json.loads(f'"{m.group(1)}"')[:1500]
    except Exception as e:  # noqa: BLE001 - the oEmbed part already succeeded
        rep.errors.append(f"YouTube page: {type(e).__name__}")


def _tiktok(rep: SocialReport, url: str, f: SafeFetcher) -> None:
    d = _json(f, f"https://www.tiktok.com/oembed?url={quote(url, safe='')}")
    rep.metadata.update({"title": d.get("title"), "source": "TikTok oEmbed"})
    if d.get("thumbnail_url"):
        rep.media.append({"kind": "thumbnail", "url": d["thumbnail_url"]})


def _bluesky(rep: SocialReport, handle: str, rkey: str, f: SafeFetcher) -> None:
    did = handle if handle.startswith("did:") else _json(
        f, f"https://public.api.bsky.app/xrpc/com.atproto.identity.resolveHandle?handle={quote(handle)}").get("did")
    if not did:
        raise LookupError("handle did not resolve")
    uri = f"at://{did}/app.bsky.feed.post/{rkey}"
    d = _json(f, f"https://public.api.bsky.app/xrpc/app.bsky.feed.getPostThread?uri={quote(uri, safe='')}&depth=0&parentHeight=0")
    post = d.get("thread", {}).get("post", {})
    rec = post.get("record", {})
    rep.metadata.update({"text": (rec.get("text") or "")[:2000], "created_at": rec.get("createdAt"), "indexed_at": post.get("indexedAt"),
                         "langs": rec.get("langs"), "source": "Bluesky public AppView"})
    emb = post.get("embed") or {}
    for im in (emb.get("images") or (emb.get("media") or {}).get("images") or []):
        if im.get("fullsize"):
            rep.media.append({"kind": "image", "url": im["fullsize"], "alt": (im.get("alt") or "")[:300]})
    if emb.get("external"):
        rep.metadata["external_link"] = emb["external"].get("uri")


def _mastodon(rep: SocialReport, host: str, sid: str, f: SafeFetcher) -> None:
    d = _json(f, f"https://{host}/api/v1/statuses/{sid}")
    if d.get("visibility") not in (None, "public", "unlisted"):
        raise LookupError("not a public post")
    rep.metadata.update({"text": _strip_tags(d.get("content") or "")[:2000], "created_at": d.get("created_at"),
                         "edited_at": d.get("edited_at"), "language": d.get("language"), "source": f"{host} public API"})
    for m in d.get("media_attachments", []):
        if m.get("url") and m.get("type") in ("image", "gifv", "video"):
            rep.media.append({"kind": m["type"], "url": m.get("preview_url") or m["url"], "alt": (m.get("description") or "")[:300]})


def _reddit(rep: SocialReport, pid: str, f: SafeFetcher) -> None:
    d = _json(f, f"https://www.reddit.com/comments/{pid}.json?limit=1&raw_json=1")
    post = d[0]["data"]["children"][0]["data"]
    rep.metadata.update({"title": post.get("title"), "text": (post.get("selftext") or "")[:2000],
                         "created_utc": _iso_ms(float(post["created_utc"]) * 1000) if post.get("created_utc") else None,
                         "subreddit": post.get("subreddit"), "link": post.get("url_overridden_by_dest"),
                         "edited": bool(post.get("edited")), "source": "reddit .json"})
    for img in (post.get("preview") or {}).get("images", [])[:4]:
        u = (img.get("source") or {}).get("url")
        if u:
            rep.media.append({"kind": "image", "url": html.unescape(u)})


def _telegram(rep: SocialReport, channel: str, msg: str, f: SafeFetcher) -> None:
    r = f.get(f"https://t.me/{channel}/{msg}?embed=1&mode=tme", accept="text/html")
    if r.status != 200:
        raise LookupError(f"HTTP {r.status}")
    h = r.body.decode("utf-8", errors="replace")
    text = re.search(r'<div class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', h, re.S)
    when = re.search(r'<time[^>]+datetime="([^"]+)"', h)
    rep.metadata.update({"text": _strip_tags(text.group(1))[:2000] if text else None, "created_at": when.group(1) if when else None,
                         "views": (re.search(r'tgme_widget_message_views">([^<]+)<', h) or [None, None])[1],
                         "source": "t.me public embed"})
    for u in re.findall(r"tgme_widget_message_photo_wrap[^>]+background-image:url\('([^']+)'\)", h)[:4]:
        rep.media.append({"kind": "image", "url": u})


def analyze_post(url: str, f: SafeFetcher | None = None, fetch: bool = True) -> SocialReport:
    rep = SocialReport(url=url.strip())
    platform, groups = identify(url)
    rep.platform = platform
    if platform:
        rep.post_id = groups[-1] if groups else None
        rep.id_time_utc, rep.id_time_note = decode_time(platform, groups)
    plain = re.sub(r"^https?://", "", url.strip())
    rep.links = {"wayback_all": f"https://web.archive.org/web/*/{plain}", "archive_today": f"https://archive.ph/{plain}",
                 "ghostarchive": f"https://ghostarchive.org/search?term={quote(url.strip(), safe='')}"}
    if not platform or not fetch:
        return rep
    f = f or SafeFetcher(timeout_s=15.0)
    try:
        if platform == "x":
            _x(rep, url, f)
        elif platform == "youtube":
            _youtube(rep, groups[0], f)
        elif platform == "tiktok":
            _tiktok(rep, url, f)
        elif platform == "bluesky":
            _bluesky(rep, groups[0], groups[1], f)
        elif platform == "mastodon":
            _mastodon(rep, groups[0], groups[1], f)
        elif platform == "reddit":
            _reddit(rep, groups[0], f)
        elif platform == "telegram":
            _telegram(rep, groups[0], groups[1], f)
        else:
            rep.errors.append(f"{platform}: content needs a login; only the ID time is available")
    except Exception as e:  # noqa: BLE001 - one source failing is a result
        rep.errors.append(f"{platform} metadata: {type(e).__name__}: {str(e)[:160]}")
    _consistency(rep)
    return rep


def _consistency(rep: SocialReport) -> None:
    meta_t = rep.metadata.get("created_at") or rep.metadata.get("created_utc") or rep.metadata.get("upload_date")
    if rep.id_time_utc and meta_t:
        try:
            a = dt.datetime.fromisoformat(rep.id_time_utc)
            b = dt.datetime.fromisoformat(str(meta_t).replace("Z", "+00:00"))
            if b.tzinfo is None:
                b = b.replace(tzinfo=dt.UTC)
            gap = abs((a - b).total_seconds())
            if gap > 86400 * 2:
                rep.findings.append({"severity": "medium", "detail": f"time in the ID and the platform's stated time differ by {gap / 86400:.1f} days"})
            else:
                rep.findings.append({"severity": "info", "detail": "ID time agrees with the platform's stated time"})
        except ValueError:
            pass
    if rep.metadata.get("edited_at") or rep.metadata.get("edited"):
        rep.findings.append({"severity": "low", "detail": "the post was edited after publication"})


def youtube_id(url: str) -> str | None:
    p, g = identify(url)
    if p == "youtube":
        return g[0]
    q = parse_qs(urlsplit(url).query)
    return q.get("v", [None])[0]

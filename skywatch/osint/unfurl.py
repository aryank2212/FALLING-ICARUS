"""Unfurl a URL: what is hidden in its path and parameters (#57). Offline.

Finds nested URLs (redirectors, trackers, "url=" parameters, repeated percent-encoding),
base64 that decodes to text/JSON/URLs, timestamps (unix seconds/ms, UUIDv1, MongoDB ObjectId,
ULID, KSUID) and known tracking parameters, and returns a cleaned link with tracking removed.

Some share parameters identify the person who shared the link (Instagram ``igsh``, YouTube/Spotify
``si``, Mailchimp ``mc_eid``, HubSpot ``_hsenc``). Those are flagged so the analyst can strip them
before sharing; they are never decoded or looked up.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

TRACKING = {
    "utm_source": "campaign source", "utm_medium": "campaign medium", "utm_campaign": "campaign name", "utm_term": "campaign term",
    "utm_content": "campaign content", "utm_id": "campaign id", "fbclid": "Facebook click id", "gclid": "Google Ads click id",
    "dclid": "Google display click id", "gbraid": "Google Ads (iOS) id", "wbraid": "Google Ads (web-to-app) id",
    "msclkid": "Microsoft Ads click id", "ttclid": "TikTok Ads click id", "twclid": "X Ads click id", "li_fat_id": "LinkedIn click id",
    "yclid": "Yandex click id", "_ga": "Google Analytics client id", "_gl": "Google cross-domain linker", "mc_cid": "Mailchimp campaign",
    "ref": "referrer tag", "ref_src": "referrer source", "ref_url": "referrer URL", "spm": "Alibaba tracking", "scm": "Alibaba tracking",
    "s": "share tag (some platforms)", "t": "share tag or start time",
}
SHARER = {"igsh": "Instagram share id (links to the sharing account)", "igshid": "Instagram share id (links to the sharing account)",
          "si": "share id (YouTube/Spotify: tied to the sharing account)", "mc_eid": "Mailchimp recipient id (identifies the e-mail recipient)",
          "_hsenc": "HubSpot recipient token", "_hsmi": "HubSpot message id", "sh": "share id", "share_id": "share id",
          "rcm": "LinkedIn share token", "xmt": "Threads share token", "mibextid": "Facebook share id", "sfnsn": "Facebook share source"}
URL_PARAMS = {"url", "u", "q", "target", "dest", "destination", "redirect", "redirect_uri", "redir", "next", "continue",
              "return", "returnto", "return_to", "goto", "link", "out", "to", "r", "l", "href", "uddg"}


@dataclass
class UnfurlReport:
    url: str
    scheme: str = ""
    host: str = ""
    path_segments: list[str] = field(default_factory=list)
    params: list[dict[str, Any]] = field(default_factory=list)
    nested_urls: list[str] = field(default_factory=list)
    timestamps: list[dict[str, str]] = field(default_factory=list)
    decoded: list[dict[str, str]] = field(default_factory=list)
    tracking: list[dict[str, str]] = field(default_factory=list)
    sharer_ids: list[dict[str, str]] = field(default_factory=list)
    clean_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _plausible_s(s: float) -> bool:
    return 946684800 <= s <= dt.datetime.now(dt.UTC).timestamp() + 86400 * 365 * 5   # 2000 .. +5 years


def _iso(s: float) -> str:
    return dt.datetime.fromtimestamp(s, dt.UTC).isoformat(timespec="seconds")


CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
B62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def timestamps_in(token: str, where: str) -> list[dict[str, str]]:
    out = []
    t = token.strip()
    if re.fullmatch(r"\d{10}", t) and _plausible_s(int(t)):
        out.append({"where": where, "value": t, "kind": "unix seconds", "utc": _iso(int(t))})
    elif re.fullmatch(r"\d{13}", t) and _plausible_s(int(t) / 1000):
        out.append({"where": where, "value": t, "kind": "unix milliseconds", "utc": _iso(int(t) / 1000)})
    if re.fullmatch(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-1[0-9a-fA-F]{3}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", t):
        u = uuid.UUID(t)
        s = (u.time - 0x01B21DD213814000) / 1e7
        if _plausible_s(s):
            out.append({"where": where, "value": t, "kind": "UUID version 1", "utc": _iso(s)})
    if re.fullmatch(r"[0-9a-f]{24}", t):
        s = int(t[:8], 16)
        if _plausible_s(s):
            out.append({"where": where, "value": t, "kind": "MongoDB ObjectId (if it is one)", "utc": _iso(s)})
    if re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", t.upper()) and not t.isdigit():
        ms = 0
        for ch in t.upper()[:10]:
            ms = ms * 32 + CROCKFORD.index(ch)
        if _plausible_s(ms / 1000):
            out.append({"where": where, "value": t, "kind": "ULID (if it is one)", "utc": _iso(ms / 1000)})
    if re.fullmatch(r"[0-9A-Za-z]{27}", t):
        n = 0
        for ch in t:
            n = n * 62 + B62.index(ch)
        s = (n >> 128) + 1400000000
        if _plausible_s(s):
            out.append({"where": where, "value": t, "kind": "KSUID (if it is one)", "utc": _iso(s)})
    return out


def _b64(s: str) -> str | None:
    if len(s) < 12 or not re.fullmatch(r"[A-Za-z0-9+/_-]+={0,2}", s):
        return None
    try:
        raw = base64.urlsafe_b64decode(s.replace("+", "-").replace("/", "_") + "=" * (-len(s) % 4))
    except (binascii.Error, ValueError):
        return None
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    printable = sum(ch.isprintable() for ch in txt) / max(1, len(txt))
    return txt if printable > 0.95 and len(txt) >= 6 else None


def unfurl(url: str, depth: int = 0) -> UnfurlReport:
    rep = UnfurlReport(url=url.strip())
    u = urlsplit(rep.url if "://" in rep.url else "http://" + rep.url)
    rep.scheme, rep.host = u.scheme, (u.hostname or "").lower()
    rep.path_segments = [unquote(p) for p in u.path.split("/") if p][:30]
    for seg in rep.path_segments:
        rep.timestamps += timestamps_in(seg, "path")
    kept = []
    for k, v in parse_qsl(u.query, keep_blank_values=True):
        kl = k.lower()
        val = v
        for _ in range(3):   # repeated percent-encoding
            nv = unquote(val)
            if nv == val:
                break
            val = nv
        entry: dict[str, Any] = {"name": k, "value": val[:300]}
        if kl in SHARER:
            rep.sharer_ids.append({"param": k, "meaning": SHARER[kl]})
            entry["note"] = SHARER[kl]
        elif kl in TRACKING or kl.startswith("utm_"):
            rep.tracking.append({"param": k, "meaning": TRACKING.get(kl, "campaign tracking"), "value": val[:120]})
        else:
            kept.append((k, v))
        if re.match(r"https?://", val, re.I) or (kl in URL_PARAMS and re.match(r"(?:https?://|www\.)", val, re.I)):
            rep.nested_urls.append(val[:500])
        dec = _b64(val)
        if dec:
            rep.decoded.append({"param": k, "base64": dec[:300]})
            m = re.search(r"https?://[^\s\"'<>]+", dec)
            if m:
                rep.nested_urls.append(m.group(0)[:500])
            if dec.lstrip().startswith("{"):
                try:
                    j = json.loads(dec)
                    entry["json"] = j if len(json.dumps(j)) < 600 else "(large JSON)"
                except json.JSONDecodeError:
                    pass
        rep.timestamps += timestamps_in(val, f"param {k}")
        rep.params.append(entry)
    if u.fragment:
        for _k, v in parse_qsl(u.fragment):
            if re.match(r"https?://", unquote(v), re.I):
                rep.nested_urls.append(unquote(v)[:500])
    rep.clean_url = urlunsplit((u.scheme, u.netloc, u.path, urlencode(kept), ""))
    rep.nested_urls = list(dict.fromkeys(rep.nested_urls))[:10]
    if depth < 2:   # a redirector that wraps a redirector
        for n in list(rep.nested_urls):
            sub = unfurl(n, depth + 1)
            rep.nested_urls += [x for x in sub.nested_urls if x not in rep.nested_urls]
            rep.timestamps += sub.timestamps
    return rep

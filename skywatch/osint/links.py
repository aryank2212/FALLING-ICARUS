"""Link analysis: where does a link really go, and does it look like phishing?

* Static checks work offline: shorteners, punycode / mixed-script (homoglyph) hosts,
  brand lookalikes, brand names in subdomains, IP-literal hosts, userinfo tricks,
  deep subdomains, risky TLDs, plain HTTP, credential-bait paths.
* Live checks use the SSRF-safe fetcher: the full redirect chain, meta-refresh
  hops (followed, never JavaScript), the landing page title, and password forms
  that post to a different domain.

The output is a list of indicators with severities, not a verdict: legitimate
sites trip some of these and careful phishing avoids them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

from .fetch import FetchBlocked, SafeFetcher

SHORTENERS = {"bit.ly", "t.co", "tinyurl.com", "goo.gl", "ow.ly", "buff.ly", "is.gd", "rebrand.ly", "cutt.ly", "rb.gy",
              "shorturl.at", "t.ly", "lnkd.in", "s.id", "tiny.cc", "bl.ink", "short.io", "v.gd", "qrco.de", "tr.im"}
# Two-label public suffixes common enough to matter; a full Public Suffix List is out of scope here.
SECOND_LEVEL = {"co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au", "co.nz", "co.jp", "co.in", "net.in",
                "org.in", "com.br", "com.mx", "co.za", "com.cn", "com.tr", "co.kr", "com.sg", "com.hk", "gov.in", "ac.in"}
RISKY_TLDS = {"zip", "mov", "top", "xyz", "click", "country", "gq", "tk", "ml", "cf", "ga", "work", "rest", "cam", "monster"}
BRANDS = {  # brand keyword -> legitimate registered domains
    "paypal": {"paypal.com"}, "google": {"google.com", "youtube.com", "gmail.com"}, "apple": {"apple.com", "icloud.com"},
    "microsoft": {"microsoft.com", "live.com", "office.com", "outlook.com"}, "amazon": {"amazon.com", "amazon.in", "amazon.co.uk"},
    "facebook": {"facebook.com", "fb.com"}, "instagram": {"instagram.com"}, "whatsapp": {"whatsapp.com"},
    "netflix": {"netflix.com"}, "linkedin": {"linkedin.com"}, "github": {"github.com"}, "dropbox": {"dropbox.com"},
    "binance": {"binance.com"}, "coinbase": {"coinbase.com"}, "metamask": {"metamask.io"}, "steam": {"steampowered.com", "steamcommunity.com"},
    "dhl": {"dhl.com"}, "fedex": {"fedex.com"}, "usps": {"usps.com"},
}
CONFUSABLE = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "@": "a", "$": "s", "|": "l",
                            "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j", "ԁ": "d",
                            "ɡ": "g", "ո": "n", "ı": "i", "ӏ": "l"})
BAIT = re.compile(r"(login|log-in|signin|sign-in|verify|verification|account|secure|update|wallet|password|unlock|suspend|confirm)", re.I)


def registered_domain(host: str) -> str:
    labels = host.lower().rstrip(".").split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in SECOND_LEVEL:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def _scripts(s: str) -> set[str]:
    out = set()
    for ch in s:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            out.add(name.split(" ")[0] if name else "UNKNOWN")
    return out


def skeleton(s: str) -> str:
    s = unicodedata.normalize("NFKC", s.lower()).translate(CONFUSABLE)
    return s.replace("rn", "m").replace("vv", "w").replace("cl", "d")


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@dataclass
class Indicator:
    id: str
    severity: str  # info | low | medium | high
    detail: str


@dataclass
class LinkReport:
    input: str
    host: str = ""
    host_unicode: str = ""
    registered_domain: str = ""
    shortener: bool = False
    chain: list[dict[str, Any]] = field(default_factory=list)
    final_url: str | None = None
    final_registered_domain: str | None = None
    page: dict[str, Any] = field(default_factory=dict)
    indicators: list[Indicator] = field(default_factory=list)
    risk: str = "low"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def static_indicators(url: str) -> tuple[dict[str, Any], list[Indicator]]:
    ind: list[Indicator] = []
    raw = url.strip()
    if raw.lower().startswith(("data:", "javascript:", "vbscript:")):
        return {}, [Indicator("dangerous_scheme", "high", f"'{raw.split(':')[0]}:' URLs can carry executable content")]
    u = urlsplit(raw if "://" in raw else "http://" + raw)
    host = (u.hostname or "").rstrip(".").lower()
    if not host:
        return {}, [Indicator("no_host", "medium", "no host in URL")]
    try:
        uni = host.encode("ascii").decode("idna") if "xn--" in host else host
    except UnicodeError:
        uni = host
    try:
        ascii_host = uni.encode("idna").decode("ascii") if uni != host or not host.isascii() else host
    except UnicodeError:
        return {}, [Indicator("invalid_host", "medium", "host is not a valid internationalised domain name")]
    reg = registered_domain(ascii_host)
    info = {"host": ascii_host, "host_unicode": uni, "registered_domain": reg}

    if u.username or "@" in u.netloc:
        ind.append(Indicator("userinfo", "high", f"text before '@' ({u.username!r}) disguises the real host '{host}'"))
    if re.fullmatch(r"[\d.]+|\[?[0-9a-f:]+\]?", host):
        ind.append(Indicator("ip_host", "medium", "link points to a raw IP address instead of a domain"))
    if "xn--" in ascii_host:
        ind.append(Indicator("punycode", "medium", f"internationalised domain: displays as '{uni}'"))
    for label in uni.split("."):
        sc = _scripts(label) - {"DIGIT"}
        if len(sc) > 1:
            ind.append(Indicator("mixed_script", "high", f"label '{label}' mixes scripts {sorted(sc)} (homoglyph attack)"))
    if reg in SHORTENERS:
        ind.append(Indicator("shortener", "info", f"{reg} is a link shortener: the destination is hidden until expanded"))
    if ascii_host.count(".") >= 4:
        ind.append(Indicator("deep_subdomains", "low", f"{ascii_host.count('.') + 1} host labels"))
    tld = ascii_host.rsplit(".", 1)[-1]
    if tld in RISKY_TLDS:
        ind.append(Indicator("risky_tld", "low", f".{tld} is heavily used for abuse"))
    if u.scheme == "http":
        ind.append(Indicator("no_tls", "low", "plain HTTP: content can be altered in transit"))
    path = unquote(u.path + "?" + u.query)
    if BAIT.search(path) or BAIT.search(ascii_host.replace(reg, "")):
        ind.append(Indicator("credential_bait", "low", "login/verify-style wording in host or path"))
    if len(raw) > 200:
        ind.append(Indicator("long_url", "info", f"{len(raw)} characters"))

    sub = ascii_host[: -len(reg)].rstrip(".") if ascii_host.endswith(reg) else ""
    reg_uni_label = registered_domain(uni).split(".")[0]  # the label a user reads, e.g. 'pаypal' in pаypal.co.uk
    sk = skeleton(reg_uni_label)
    for brand, legit in BRANDS.items():
        if reg in legit:
            continue
        if re.search(rf"(^|[.-]){brand}([.-]|$)", sub):
            ind.append(Indicator("brand_in_subdomain", "high", f"'{brand}' appears in the subdomain but the real domain is {reg}"))
        hyphen_combo = re.search(rf"(^|-){brand}(-|$)", reg_uni_label) is not None and reg_uni_label != brand
        lookalike = sk == brand and reg_uni_label != brand          # homoglyph / digit swaps (paypa1, gооgle)
        typo = len(brand) >= 6 and _lev(sk, brand) == 1              # one edit away, long brands only (no 'apply' vs 'apple')
        if lookalike or typo or hyphen_combo:
            how = "homoglyph/digit lookalike" if lookalike else "one character off" if typo else "brand plus extra words"
            ind.append(Indicator("brand_lookalike", "high", f"{reg} resembles '{brand}' ({how}) but is not {sorted(legit)[0]}"))
    return info, ind


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title, self._in_title = "", False
        self.forms: list[dict[str, Any]] = []
        self.meta_refresh: str | None = None
        self.js_redirect = False
        self._script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "title":
            self._in_title = True
        elif tag == "form":
            self.forms.append({"action": a.get("action", ""), "password": False})
        elif tag == "input" and a.get("type", "").lower() == "password" and self.forms:
            self.forms[-1]["password"] = True
        elif tag == "meta" and a.get("http-equiv", "").lower() == "refresh":
            m = re.search(r"url\s*=\s*['\"]?([^'\";]+)", a.get("content", ""), re.I)
            if m:
                self.meta_refresh = m.group(1).strip()
        elif tag == "script":
            self._script = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "script":
            self._script = False

    def handle_data(self, data: str) -> None:
        if self._in_title and len(self.title) < 200:
            self.title += data.strip()
        if self._script and re.search(r"(window|document|top)\.location(\.href|\.replace)?\s*[=(]", data):
            self.js_redirect = True


def analyze(url: str, fetch: bool = True, fetcher: SafeFetcher | None = None, max_meta_hops: int = 2) -> LinkReport:
    rep = LinkReport(input=url[:2000])
    info, ind = static_indicators(url)
    rep.host, rep.host_unicode, rep.registered_domain = info.get("host", ""), info.get("host_unicode", ""), info.get("registered_domain", "")
    rep.shortener = rep.registered_domain in SHORTENERS
    rep.indicators = ind
    if fetch and info and not any(i.id in ("dangerous_scheme", "userinfo") for i in ind):
        f = fetcher or SafeFetcher(max_bytes=500_000)
        target = url if "://" in url else "https://" + url
        final_url = target  # always replaced by the first fetch (or the fetch raises)
        try:
            for _ in range(max_meta_hops + 1):
                r = f.get(target, accept="text/html,application/xhtml+xml;q=0.9,*/*;q=0.5")
                rep.chain += [{"url": h.url, "status": h.status, "ip": h.ip, "error": h.error} for h in r.chain]
                final_url = rep.final_url = r.final_url
                p = _PageParser()
                if "html" in r.content_type.lower() and r.body:
                    p.feed(r.text(500_000))
                if p.meta_refresh:
                    target = urljoin(r.final_url, p.meta_refresh)
                    rep.chain.append({"url": target, "status": "meta-refresh", "ip": None, "error": None})
                    continue
                break
            rep.page = {"status": r.status, "content_type": r.content_type.split(";")[0], "title": p.title[:160],
                        "server": r.headers.get("server"), "js_redirect_detected": p.js_redirect,
                        "password_forms": [fm for fm in p.forms if fm["password"]][:5]}
            fh = (urlsplit(final_url).hostname or "").lower()
            rep.final_registered_domain = registered_domain(fh) if fh else None
            if rep.final_registered_domain and rep.final_registered_domain != rep.registered_domain:
                redirect_sev = "info" if rep.shortener else "medium"
                rep.indicators.append(Indicator("cross_domain_redirect", redirect_sev, f"lands on {rep.final_registered_domain}"))
                _, final_ind = static_indicators(final_url)
                rep.indicators += [Indicator(i.id, i.severity, "final URL: " + i.detail) for i in final_ind if i.id != "shortener"]
            for fm in rep.page["password_forms"]:
                act_host = urlsplit(urljoin(final_url, fm["action"] or final_url)).hostname or ""
                if act_host and registered_domain(act_host) != rep.final_registered_domain:
                    rep.indicators.append(Indicator("password_form_offsite", "high", f"password form submits to {act_host}"))
                elif rep.final_registered_domain:
                    rep.indicators.append(Indicator("password_form", "low", "page asks for a password"))
            if p.js_redirect:
                rep.indicators.append(Indicator("js_redirect", "low", "page contains a JavaScript redirect (not followed)"))
        except FetchBlocked as e:
            if str(e).startswith("cannot resolve"):
                rep.error = str(e)
                rep.indicators.append(Indicator("unresolvable", "medium", "domain does not resolve (taken down, not live yet, or mistyped)"))
            else:
                rep.error = f"blocked: {e}"
                rep.indicators.append(Indicator("blocked_target", "medium", f"not fetched for safety: {e}"))
    sev = [i.severity for i in rep.indicators]
    rep.risk = "high" if "high" in sev else "medium" if sev.count("medium") >= 1 or sev.count("low") >= 3 else "low"
    return rep

"""Infrastructure intelligence for domains, hosts and IPs (#57). Adds to osint/domain.py:

* **IP**: reverse DNS, RDAP network/organisation, and Shodan's free InternetDB (open ports,
  software CPEs, tags, known CVEs; no key, no active scanning by us)
* **web fingerprint** of the landing page: server and framework headers, CMS/framework/CDN
  signatures, analytics and ad IDs (UA-/G-/GTM-/ca-pub-/pixel IDs link sites run by the same
  operator), the favicon hash Shodan indexes, robots.txt / security.txt / sitemap size
* **TLS certificate** as served: issuer, subject, validity, alternative names
* **mail security**: SPF and DMARC policy (spoofable domains are a phishing signal)
* **lookalike domains** (typosquats, homoglyphs, TLD swaps) and which of them resolve
* **history**: urlscan.io public scans and AlienVault OTX passive DNS / threat pulses (no key; both
  optional and skipped quietly when rate-limited)

Everything is passive: public records and the pages anyone would load. Nothing logs in, scans
ports, or submits the target anywhere.
"""

from __future__ import annotations

import base64
import datetime as dt
import ipaddress
import json
import re
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

from .domain import DOH, RR_TYPES, ip_network, normalize_domain
from .fetch import FetchBlocked, SafeFetcher, check_url
from .links import registered_domain


# ---------------------------------------------------------------- murmur3 (Shodan favicon hash)
def mmh3_32(data: bytes, seed: int = 0) -> int:
    """MurmurHash3 x86 32-bit, signed (same value as the mmh3 package)."""
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h = seed & 0xFFFFFFFF
    n = len(data) // 4
    for i in range(n):
        k = int.from_bytes(data[4 * i:4 * i + 4], "little")
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
        h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = data[4 * n:]
    k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h - (1 << 32) if h & 0x80000000 else h


def favicon_hash(data: bytes) -> int:
    """Shodan's http.favicon.hash: murmur3 of the base64 text with newlines every 76 characters."""
    return mmh3_32(base64.encodebytes(data))


# ---------------------------------------------------------------- technology signatures
TECH: list[tuple[str, str, str]] = [   # (name, where: header|html|cookie, regex)
    ("WordPress", "html", r"/wp-content/|/wp-includes/|<meta name=\"generator\" content=\"WordPress"),
    ("Drupal", "html", r"Drupal\.settings|/sites/default/files/|content=\"Drupal"), ("Joomla", "html", r"/media/jui/|content=\"Joomla"),
    ("Shopify", "html", r"cdn\.shopify\.com|Shopify\.theme"), ("Wix", "html", r"static\.wixstatic\.com|wix-bolt"),
    ("Squarespace", "html", r"static1\.squarespace\.com|Squarespace"), ("Ghost", "html", r"content=\"Ghost "),
    ("Webflow", "html", r"webflow\.(?:js|com)"), ("Tilda", "html", r"tildacdn\.com"), ("Blogger", "html", r"blogger\.com/static|\.blogspot\."),
    ("Next.js", "html", r"/_next/static/|__NEXT_DATA__"), ("Nuxt", "html", r"/_nuxt/|__NUXT__"), ("Gatsby", "html", r"___gatsby"),
    ("React", "html", r"data-reactroot|react(?:\.production)?\.min\.js"), ("Vue.js", "html", r"vue(?:\.runtime)?(?:\.min)?\.js|data-v-[0-9a-f]{8}"),
    ("Angular", "html", r"ng-version=|angular(?:\.min)?\.js"), ("jQuery", "html", r"jquery(?:-\d[\d.]*)?(?:\.min)?\.js"),
    ("Bootstrap", "html", r"bootstrap(?:\.min)?\.(?:css|js)"), ("Tailwind CSS", "html", r"tailwind"),
    ("Laravel", "cookie", r"laravel_session|XSRF-TOKEN"), ("Django", "cookie", r"csrftoken|sessionid"), ("PHP", "cookie", r"PHPSESSID"),
    ("ASP.NET", "cookie", r"ASP\.NET_SessionId|\.ASPXAUTH"), ("Java", "cookie", r"JSESSIONID"),
    ("Cloudflare", "header", r"cf-ray|server: cloudflare"), ("Fastly", "header", r"x-served-by: cache-|fastly"),
    ("Akamai", "header", r"akamai|x-akamai"), ("Amazon CloudFront", "header", r"x-amz-cf-|cloudfront"),
    ("Vercel", "header", r"x-vercel-id|server: vercel"), ("Netlify", "header", r"x-nf-request-id|server: netlify"),
    ("GitHub Pages", "header", r"server: github\.com"), ("nginx", "header", r"server: nginx"), ("Apache", "header", r"server: apache"),
    ("Microsoft IIS", "header", r"server: microsoft-iis"), ("LiteSpeed", "header", r"server: litespeed"), ("OpenResty", "header", r"server: openresty"),
    ("Google Tag Manager", "html", r"googletagmanager\.com/gtm\.js"), ("Google Analytics", "html", r"google-analytics\.com|gtag\(|googletagmanager\.com/gtag"),
    ("Meta Pixel", "html", r"connect\.facebook\.net/[^\"']+/fbevents\.js|fbq\("), ("Yandex Metrica", "html", r"mc\.yandex\.ru/metrika"),
    ("Hotjar", "html", r"static\.hotjar\.com"), ("Microsoft Clarity", "html", r"clarity\.ms/tag"), ("Matomo", "html", r"matomo\.js|piwik\.js"),
    ("Baidu Tongji", "html", r"hm\.baidu\.com/hm\.js"), ("Google AdSense", "html", r"pagead2\.googlesyndication\.com"),
    ("reCAPTCHA", "html", r"google\.com/recaptcha"), ("hCaptcha", "html", r"hcaptcha\.com"), ("Cloudflare Turnstile", "html", r"challenges\.cloudflare\.com/turnstile"),
]
TRACKER_IDS: list[tuple[str, str]] = [
    ("Google Analytics (UA)", r"\bUA-\d{4,10}-\d{1,4}\b"), ("Google Analytics 4", r"\bG-[A-Z0-9]{8,12}\b"),
    ("Google Tag Manager", r"\bGTM-[A-Z0-9]{4,9}\b"), ("Google Ads", r"\bAW-\d{8,12}\b"), ("Google AdSense", r"\bca-pub-\d{10,20}\b"),
    ("Meta Pixel", r"fbq\(\s*['\"]init['\"]\s*,\s*['\"](\d{10,20})['\"]"), ("Yandex Metrica", r"ym\(\s*(\d{5,12})\s*,\s*['\"]init"),
    ("Hotjar", r"hjid\s*[:=]\s*(\d{5,10})"), ("Microsoft Clarity", r"clarity\.ms/tag/([a-z0-9]{8,12})"),
]


@dataclass
class HostReport:
    target: str
    host: str = ""
    ips: list[str] = field(default_factory=list)
    ip_intel: list[dict[str, Any]] = field(default_factory=list)
    web: dict[str, Any] = field(default_factory=dict)
    tls: dict[str, Any] = field(default_factory=dict)
    mail: dict[str, Any] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=dict)
    lookalikes: dict[str, Any] = field(default_factory=dict)
    links: dict[str, str] = field(default_factory=dict)
    findings: list[dict[str, str]] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _doh(name: str, rtype: str, f: SafeFetcher) -> list[str]:
    r = f.get(f"{DOH}?name={quote(name)}&type={rtype}", accept="application/dns-json")
    if r.status != 200:
        raise LookupError(f"DoH HTTP {r.status}")
    j = json.loads(r.body)
    return [a["data"] for a in j.get("Answer", []) if a.get("type") == RR_TYPES.get(rtype, -1) or rtype == "PTR" and a.get("type") == 12]


def ptr(ip: str, f: SafeFetcher) -> list[str]:
    rev = ipaddress.ip_address(ip).reverse_pointer
    return [x.rstrip(".") for x in _doh(rev, "PTR", f)]


def internetdb(ip: str, f: SafeFetcher) -> dict[str, Any]:
    r = f.get(f"https://internetdb.shodan.io/{ip}", accept="application/json")
    if r.status == 404:
        return {"ip": ip, "ports": [], "note": "no record in InternetDB"}
    if r.status != 200:
        raise LookupError(f"InternetDB HTTP {r.status}")
    d = json.loads(r.body)
    return {"ip": ip, "ports": d.get("ports", []), "hostnames": d.get("hostnames", [])[:20], "cpes": d.get("cpes", [])[:20],
            "tags": d.get("tags", []), "vulns": d.get("vulns", [])[:30]}


def ip_report(ip: str, f: SafeFetcher | None = None) -> dict[str, Any]:
    f = f or SafeFetcher()
    a = ipaddress.ip_address(ip)
    if not a.is_global:
        return {"ip": ip, "error": "not a public IP address"}
    out: dict[str, Any] = {"ip": ip}
    for key, fn in (("reverse_dns", lambda: ptr(ip, f)), ("network", lambda: ip_network(ip, f)), ("internetdb", lambda: internetdb(ip, f))):
        try:
            out[key] = fn()
        except (LookupError, FetchBlocked, ValueError, KeyError, json.JSONDecodeError) as e:
            out.setdefault("errors", {})[key] = f"{type(e).__name__}: {str(e)[:120]}"
    out["links"] = {"shodan": f"https://www.shodan.io/host/{ip}", "censys": f"https://search.censys.io/hosts/{ip}",
                    "virustotal": f"https://www.virustotal.com/gui/ip-address/{ip}", "abuseipdb": f"https://www.abuseipdb.com/check/{ip}",
                    "viewdns_reverse_ip": f"https://viewdns.info/reverseip/?host={ip}&t=1"}
    return out


def web_fingerprint(url: str, f: SafeFetcher) -> dict[str, Any]:
    r = f.get(url, accept="text/html,application/xhtml+xml,*/*;q=0.8")
    out: dict[str, Any] = {"final_url": r.final_url, "status": r.status, "redirects": len(r.chain) - 1, "headers": r.headers}
    if r.status is None:
        raise LookupError(r.chain[-1].error if r.chain else "fetch failed")
    html = r.body.decode("utf-8", errors="replace")[:1_500_000]
    hdr = "\n".join(f"{k}: {v}" for k, v in r.headers.items()).lower()
    cookie_names = r.headers.get("set-cookie-names", "").replace(",", " ")
    tech = []
    for name, where, pat in TECH:
        hay = html if where == "html" else hdr if where == "header" else cookie_names
        if re.search(pat, hay, re.I):
            tech.append(name)
    out["technologies"] = tech
    ids = []
    for label, pat in TRACKER_IDS:
        for m in re.finditer(pat, html):
            ids.append({"kind": label, "id": m.group(1) if m.groups() else m.group(0)})
    out["tracker_ids"] = list({(d["kind"], d["id"]): d for d in ids}.values())[:20]
    gen = re.search(r'<meta[^>]+name=["\']generator["\'][^>]+content=["\']([^"\']{1,80})', html, re.I)
    if gen:
        out["generator"] = gen.group(1)
    title = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    if title:
        out["title"] = re.sub(r"\s+", " ", title.group(1)).strip()[:200]
    lang = re.search(r'<html[^>]+lang=["\']([A-Za-z-]{2,10})', html, re.I)
    if lang:
        out["html_lang"] = lang.group(1)
    hosts = {urlsplit(u).hostname for u in re.findall(r"""(?:src|href)=["'](https?://[^"'\s>]+)""", html)}
    base_rd = registered_domain(urlsplit(r.final_url).hostname or "")
    out["third_party_hosts"] = sorted(h for h in hosts if h and registered_domain(h) != base_rd)[:40]
    # favicon
    icon = re.search(r'<link[^>]+rel=["\'][^"\']*icon[^"\']*["\'][^>]*href=["\']([^"\']+)', html, re.I)
    fav_url = urljoin(r.final_url, icon.group(1) if icon else "/favicon.ico")
    try:
        fr = f.variant(max_bytes=500_000).get(fav_url, accept="image/*,*/*")
        if fr.status == 200 and fr.body and not fr.body.lstrip().startswith(b"<"):
            h = favicon_hash(fr.body)
            out["favicon"] = {"url": fav_url, "mmh3": h, "shodan_search": f"https://www.shodan.io/search?query=http.favicon.hash%3A{h}"}
    except FetchBlocked:
        pass
    return out


def well_known(base: str, f: SafeFetcher) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in ("/robots.txt", "/.well-known/security.txt", "/sitemap.xml"):
        try:
            r = f.variant(max_bytes=600_000).get(urljoin(base, path), accept="text/plain,application/xml,*/*")
        except FetchBlocked:
            continue
        if r.status != 200 or r.body.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
            continue
        t = r.body.decode("utf-8", errors="replace")
        if path == "/robots.txt":
            out["robots_disallow"] = re.findall(r"(?im)^\s*disallow:\s*(\S+)", t)[:30]
            out["robots_sitemaps"] = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", t)[:5]
        elif path.endswith("security.txt"):
            out["security_txt"] = {k.lower(): v.strip()[:200] for k, v in re.findall(r"(?im)^\s*(Contact|Expires|Policy|Preferred-Languages):\s*(.+)$", t)}
        else:
            lastmods = sorted(re.findall(r"<lastmod>([^<]{8,40})</lastmod>", t))
            out["sitemap"] = {"urls": t.count("<loc>"), "first_lastmod": lastmods[0] if lastmods else None,
                              "last_lastmod": lastmods[-1] if lastmods else None}
    return out


def tls_certificate(host: str, f: SafeFetcher, timeout: float = 8.0) -> dict[str, Any]:
    """The certificate the server presents (connects to a vetted public IP with SNI)."""
    _, _, h, ips = check_url(f"https://{host}/", f.resolver)
    ctx = ssl.create_default_context()
    err = None
    for ip in ips[:2]:
        try:
            with socket.create_connection((ip, 443), timeout=timeout) as sock, ctx.wrap_socket(sock, server_hostname=h) as tls:
                c: Any = tls.getpeercert() or {}
                subj = {k: v for t in c.get("subject", ()) for k, v in t}
                iss = {k: v for t in c.get("issuer", ()) for k, v in t}
                sans = [v for k, v in c.get("subjectAltName", ()) if k == "DNS"]
                nb = dt.datetime.strptime(c["notBefore"], "%b %d %H:%M:%S %Y %Z").replace(tzinfo=dt.UTC)
                na = dt.datetime.strptime(c["notAfter"], "%b %d %H:%M:%S %Y %Z").replace(tzinfo=dt.UTC)
                return {"valid": True, "subject_cn": subj.get("commonName"), "subject_org": subj.get("organizationName"),
                        "issuer": iss.get("organizationName") or iss.get("commonName"), "not_before": nb.isoformat(),
                        "not_after": na.isoformat(), "age_days": (dt.datetime.now(dt.UTC) - nb).days,
                        "san_count": len(sans), "sans": sans[:25], "tls_version": tls.version()}
        except ssl.SSLCertVerificationError as e:
            return {"valid": False, "error": f"certificate does not verify: {e.verify_message}"}
        except OSError as e:
            err = e
    raise LookupError(f"TLS connection failed: {err}")


def mail_security(domain: str, f: SafeFetcher) -> dict[str, Any]:
    txt = _doh(domain, "TXT", f)
    spf = next((t.strip('"') for t in txt if "v=spf1" in t), None)
    dmarc_txt = _doh(f"_dmarc.{domain}", "TXT", f)
    dmarc = next((t.strip('"') for t in dmarc_txt if "v=DMARC1" in t), None)
    policy = re.search(r"\bp=(\w+)", dmarc or "")
    out = {"spf": spf, "dmarc": dmarc, "dmarc_policy": policy.group(1) if policy else None, "mx": _doh(domain, "MX", f)}
    out["spoofable"] = not dmarc or (policy and policy.group(1) == "none") or not spf
    return out


QWERTY = {"q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok", "o": "ipl", "p": "o",
          "a": "qsz", "s": "awdz", "d": "sefx", "f": "drgc", "g": "fthv", "h": "gyjb", "j": "hukn", "k": "jilm", "l": "kop",
          "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk"}
HOMO = {"o": ["0"], "0": ["o"], "l": ["1", "i"], "i": ["1", "l"], "1": ["l"], "e": ["3"], "a": ["4"], "s": ["5"], "m": ["rn"],
        "w": ["vv"], "g": ["q"], "b": ["d"], "d": ["b"], "rn": ["m"], "vv": ["w"], "cl": ["d"]}
TLD_SWAP = ["com", "net", "org", "co", "io", "info", "online", "site", "xyz", "top", "shop", "app", "support", "live"]


def permutations(domain: str, limit: int = 300) -> list[str]:
    rd = registered_domain(domain)
    name, _, tld = rd.partition(".")
    out: set[str] = set()
    for i in range(len(name)):
        out.add(name[:i] + name[i + 1:])                                  # omission
        out.add(name[:i] + name[i] + name[i:])                            # repetition
        if i + 1 < len(name):
            out.add(name[:i] + name[i + 1] + name[i] + name[i + 2:])      # transposition
        for c in QWERTY.get(name[i], ""):
            out.add(name[:i] + c + name[i + 1:])                          # adjacent key
        if 0 < i < len(name):
            out.add(name[:i] + "-" + name[i:])                            # hyphenation
    for a, bs in HOMO.items():
        start = 0
        while (j := name.find(a, start)) >= 0:
            for b in bs:
                out.add(name[:j] + b + name[j + len(a):])
            start = j + 1
    cands = {f"{n}.{tld}" for n in out if n and n != name and re.fullmatch(r"[a-z0-9-]{1,63}", n) and not n.startswith("-") and not n.endswith("-")}
    cands |= {f"{name}.{t}" for t in TLD_SWAP if t != tld}
    cands |= {f"{name}-{w}.{tld}" for w in ("login", "secure", "support", "verify", "account", "online")}
    return sorted(cands)[:limit]


def lookalikes(domain: str, f: SafeFetcher, limit: int = 160, workers: int = 12) -> dict[str, Any]:
    cands = permutations(domain, limit)

    def resolve(d: str) -> tuple[str, list[str]]:
        try:
            return d, _doh(d, "A", f)
        except (LookupError, FetchBlocked, json.JSONDecodeError):
            return d, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(resolve, cands))
    live = [{"domain": d, "a": ips[:3]} for d, ips in res if ips]
    return {"checked": len(cands), "registered_and_resolving": live[:60],
            "note": "Resolving lookalikes are not necessarily malicious (defensive registrations, parked pages)."}


def history(domain: str, f: SafeFetcher) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        r = f.variant(timeout_s=15).get(f"https://urlscan.io/api/v1/search/?q=domain:{quote(domain)}&size=10", accept="application/json")
        if r.status == 200:
            res = json.loads(r.body).get("results", [])
            out["urlscan"] = [{"time": x.get("task", {}).get("time"), "url": (x.get("page") or {}).get("url"),
                               "ip": (x.get("page") or {}).get("ip"), "country": (x.get("page") or {}).get("country"),
                               "server": (x.get("page") or {}).get("server"), "title": ((x.get("page") or {}).get("title") or "")[:120],
                               "result": x.get("result")} for x in res[:10]]
        else:
            out["urlscan_error"] = f"HTTP {r.status}"
    except (FetchBlocked, json.JSONDecodeError, LookupError) as e:
        out["urlscan_error"] = type(e).__name__
    try:
        r = f.variant(timeout_s=15).get(f"https://otx.alienvault.com/api/v1/indicators/domain/{quote(domain)}/passive_dns", accept="application/json")
        if r.status == 200:
            pd = json.loads(r.body).get("passive_dns", [])
            out["passive_dns"] = [{"hostname": x.get("hostname"), "address": x.get("address"), "first": x.get("first"),
                                   "last": x.get("last"), "asn": x.get("asn")} for x in pd[:40]]
        else:
            out["otx_error"] = f"HTTP {r.status}"
        r = f.variant(timeout_s=15).get(f"https://otx.alienvault.com/api/v1/indicators/domain/{quote(domain)}/general", accept="application/json")
        if r.status == 200:
            g = json.loads(r.body)
            pulses = (g.get("pulse_info") or {}).get("pulses", [])
            out["threat_pulses"] = {"count": (g.get("pulse_info") or {}).get("count", 0),
                                    "names": [p.get("name", "")[:100] for p in pulses[:8]]}
    except (FetchBlocked, json.JSONDecodeError, LookupError) as e:
        out["otx_error"] = type(e).__name__
    return out


def host_report(target: str, f: SafeFetcher | None = None, deep: bool = False) -> HostReport:
    """``target``: a URL, host name or domain. ``deep`` adds lookalike resolution (~160 DNS queries)."""
    f = f or SafeFetcher(timeout_s=12.0)
    t = target.strip()
    url = t if re.match(r"https?://", t, re.I) else f"https://{t}/"
    host = normalize_domain(urlsplit(url).hostname or t)
    rep = HostReport(target=t, host=host)
    rd = registered_domain(host)
    jobs = {
        "ips": lambda: _doh(host, "A", f) + _doh(host, "AAAA", f),
        "web": lambda: web_fingerprint(url, f),
        "tls": lambda: tls_certificate(host, f),
        "mail": lambda: mail_security(rd, f),
        "history": lambda: history(rd, f),
        "well_known": lambda: well_known(url, f),
    }
    if deep:
        jobs["lookalikes"] = lambda: lookalikes(rd, f)
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = {k: ex.submit(fn) for k, fn in jobs.items()}
        results: dict[str, Any] = {}
        for k, fu in futs.items():
            try:
                results[k] = fu.result(timeout=60)
            except Exception as e:  # noqa: BLE001 - each source is independent
                rep.errors[k] = f"{type(e).__name__}: {str(e)[:160]}"
    rep.ips = [ip for ip in results.get("ips", []) if re.fullmatch(r"[\d.]+|[0-9a-f:]+", ip)][:6]
    rep.web = results.get("web", {})
    if results.get("well_known"):
        rep.web["well_known"] = results["well_known"]
    rep.tls = results.get("tls", {})
    rep.mail = results.get("mail", {})
    rep.history = results.get("history", {})
    rep.lookalikes = results.get("lookalikes", {})
    with ThreadPoolExecutor(max_workers=4) as ex:
        rep.ip_intel = list(ex.map(lambda ip: ip_report(ip, f), rep.ips[:3]))
    rep.links = {"virustotal": f"https://www.virustotal.com/gui/domain/{rd}", "urlscan": f"https://urlscan.io/search/#domain:{rd}",
                 "crtsh": f"https://crt.sh/?q=%25.{rd}", "securitytrails": f"https://securitytrails.com/domain/{rd}/dns",
                 "dnsdumpster": "https://dnsdumpster.com/", "builtwith": f"https://builtwith.com/{rd}",
                 "wayback": f"https://web.archive.org/web/*/{rd}*", "shodan": f"https://www.shodan.io/search?query=hostname%3A{rd}"}
    _findings(rep)
    return rep


def _findings(rep: HostReport) -> None:
    F = rep.findings
    if rep.tls.get("valid") is False:
        F.append({"severity": "high", "detail": f"TLS certificate problem: {rep.tls.get('error')}"})
    elif rep.tls.get("age_days") is not None and rep.tls["age_days"] < 14:
        F.append({"severity": "low", "detail": f"certificate issued {rep.tls['age_days']} days ago"})
    if rep.mail.get("spoofable"):
        F.append({"severity": "low", "detail": "no enforced DMARC/SPF: mail from this domain can be spoofed"})
    for ip in rep.ip_intel:
        v = (ip.get("internetdb") or {}).get("vulns") or []
        if v:
            F.append({"severity": "medium", "detail": f"{ip['ip']}: InternetDB lists {len(v)} known CVE(s), e.g. {', '.join(v[:3])}"})
        tags = (ip.get("internetdb") or {}).get("tags") or []
        if any(t in tags for t in ("malware", "c2", "compromised", "phishing")):
            F.append({"severity": "high", "detail": f"{ip['ip']}: tagged {', '.join(tags)} in InternetDB"})
    tp = (rep.history.get("threat_pulses") or {}).get("count", 0)
    if tp:   # popular domains appear in many pulses as references: a pointer to read, not a verdict
        F.append({"severity": "info", "detail": f"appears in {tp} AlienVault OTX threat pulse(s) (popular domains often do; read the pulse names)"})
    if rep.web.get("tracker_ids"):
        F.append({"severity": "info", "detail": f"{len(rep.web['tracker_ids'])} analytics/ad ID(s): sites sharing an ID are usually run by the same operator"})
    live = (rep.lookalikes or {}).get("registered_and_resolving") or []
    if live:
        F.append({"severity": "info", "detail": f"{len(live)} lookalike domain(s) resolve"})

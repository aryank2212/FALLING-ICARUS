"""SSRF-safe fetcher for user-supplied URLs.

Links under investigation are attacker-controlled. A naive fetch lets a link make
the server talk to localhost, the LAN, or a cloud metadata endpoint. This fetcher:

* allows only http/https on ports 80/443, and rejects credentials in the URL
* resolves the host itself and requires EVERY address to be globally routable
* pins the connection to the vetted IP (Host header + TLS SNI keep the real
  hostname), so a DNS answer cannot change between check and connect (rebinding)
* follows redirects manually, re-validating every hop, up to a hop limit
* sends no cookies, caps body size and time, and never executes content
"""

from __future__ import annotations

import http.cookiejar
import ipaddress
import socket
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

UA = "Mozilla/5.0 (compatible; skywatch-verify/0.1; +https://github.com/aryank2212/FALLING-ICARUS)"
ALLOWED_PORTS = {80, 443}
MAX_BYTES = 2_000_000
MAX_HOPS = 10
KEEP_HEADERS = ("content-type", "content-length", "server", "location", "last-modified", "date",
                "strict-transport-security", "x-frame-options", "content-security-policy", "refresh",
                "x-powered-by", "via", "cf-ray", "x-served-by", "x-cache", "x-vercel-id", "x-nf-request-id", "x-amz-cf-id",
                "x-generator", "x-drupal-cache", "x-shopify-stage", "x-akamai-transformed")

Resolver = Callable[[str], list[str]]


class FetchBlocked(ValueError):
    """The URL or one of its redirect targets is not allowed."""


def system_resolver(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    return sorted({str(i[4][0]) for i in infos})


def _connect_order(ips: list[str]) -> list[str]:
    """IPv4 first (many networks have no IPv6 route), then IPv6; all already vetted."""
    return sorted(ips, key=lambda ip: (":" in ip, ip))


def is_public_ip(ip: str) -> bool:
    a = ipaddress.ip_address(ip.split("%")[0])
    if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped:
        a = a.ipv4_mapped
    return a.is_global and not (a.is_multicast or a.is_reserved or a.is_loopback or a.is_link_local or a.is_private)


@dataclass
class Hop:
    url: str
    status: int | None
    ip: str | None
    location: str | None = None
    error: str | None = None


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int | None
    headers: dict[str, str]
    content_type: str
    body: bytes = field(repr=False, default=b"")
    truncated: bool = False
    chain: list[Hop] = field(default_factory=list)
    elapsed_s: float = 0.0

    def text(self, limit: int = MAX_BYTES) -> str:
        return self.body[:limit].decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("body")
        d["body_bytes"] = len(self.body)
        return d


def check_url(url: str, resolver: Resolver = system_resolver) -> tuple[str, int, str, list[str]]:
    """Validate a URL; return (scheme, port, host, vetted IPs) or raise FetchBlocked."""
    try:
        u = urlsplit(url.strip())
    except ValueError as e:
        raise FetchBlocked(f"unparseable URL: {e}") from None
    if u.scheme not in ("http", "https"):
        raise FetchBlocked(f"scheme '{u.scheme}' not allowed (http/https only)")
    if u.username or u.password:
        raise FetchBlocked("credentials in URLs are not allowed")
    host = (u.hostname or "").rstrip(".").lower()
    if not host:
        raise FetchBlocked("missing host")
    try:
        port = u.port or (443 if u.scheme == "https" else 80)
    except ValueError:
        raise FetchBlocked("invalid port") from None
    if port not in ALLOWED_PORTS:
        raise FetchBlocked(f"port {port} not allowed (80/443 only)")
    try:
        ipaddress.ip_address(host)
        ips = [host]
    except ValueError:
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan", ".home.arpa")):
            raise FetchBlocked(f"host '{host}' is not public") from None
        try:
            ips = resolver(host)
        except OSError as e:
            raise FetchBlocked(f"cannot resolve '{host}': {e}") from None
    if not ips:
        raise FetchBlocked(f"'{host}' resolved to no addresses")
    bad = [ip for ip in ips if not is_public_ip(ip)]
    if bad:
        raise FetchBlocked(f"'{host}' resolves to non-public address(es) {bad}")
    return u.scheme, port, host, ips


def _pinned_url(url: str, ip: str) -> str:
    u = urlsplit(url)
    netloc = f"[{ip}]" if ":" in ip else ip
    if u.port:
        netloc += f":{u.port}"
    return u._replace(netloc=netloc).geturl()


def _refuse_all_cookies() -> http.cookiejar.CookieJar:
    """A jar that accepts no cookie, so none is ever stored or sent. Clearing the jar before each
    request is not enough once agent tools share one fetcher from several threads at a time."""
    return http.cookiejar.CookieJar(policy=http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))


class SafeFetcher:
    def __init__(self, resolver: Resolver = system_resolver, transport: httpx.BaseTransport | None = None,
                 timeout_s: float = 10.0, max_bytes: int = MAX_BYTES, max_hops: int = MAX_HOPS, user_agent: str = UA):
        self.resolver = resolver
        self.transport = transport
        self.timeout_s = timeout_s
        self.max_bytes = max_bytes
        self.max_hops = max_hops
        self.user_agent = user_agent
        self.client = httpx.Client(transport=transport, timeout=timeout_s, follow_redirects=False,
                                   headers={"User-Agent": user_agent, "Accept": "*/*"}, cookies=_refuse_all_cookies())

    def with_timeout(self, timeout_s: float) -> SafeFetcher:
        """Same resolver/transport/limits, different timeout (for slow sources such as crt.sh)."""
        return SafeFetcher(self.resolver, self.transport, timeout_s, self.max_bytes, self.max_hops, self.user_agent)

    def variant(self, timeout_s: float | None = None, max_bytes: int | None = None, user_agent: str | None = None) -> SafeFetcher:
        """Same resolver/transport (tests inject these), other limits or User-Agent."""
        return SafeFetcher(self.resolver, self.transport, timeout_s or self.timeout_s, max_bytes or self.max_bytes,
                           self.max_hops, user_agent or self.user_agent)

    def get(self, url: str, accept: str | None = None) -> FetchResult:
        t0 = time.time()
        chain: list[Hop] = []
        current = url
        for _ in range(self.max_hops + 1):
            scheme, _port, host, ips = check_url(current, self.resolver)
            headers = {"Host": urlsplit(current).netloc.split("@")[-1]}
            if accept:
                headers["Accept"] = accept
            ext = {"sni_hostname": host} if scheme == "https" else {}
            resp: httpx.Response | None = None
            ip: str | None = None
            err: httpx.HTTPError | None = None
            for ip in _connect_order(ips):  # fall back across vetted addresses on connection failure only
                self.client.cookies.clear()  # never carry cookies between hops or requests
                req = self.client.build_request("GET", _pinned_url(current, ip), headers=headers, extensions=ext)
                try:
                    resp = self.client.send(req, stream=True)
                    break
                except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                    err = e
                except httpx.HTTPError as e:
                    err = e
                    break
            if resp is None:
                chain.append(Hop(current, None, ip, error=f"{type(err).__name__}: {str(err)[:160]}"))
                return FetchResult(url, current, None, {}, "", b"", False, chain, round(time.time() - t0, 3))
            try:
                loc = resp.headers.get("location")
                chain.append(Hop(current, resp.status_code, ip, loc))
                if resp.is_redirect and loc:
                    current = urljoin(current, loc)
                    continue
                body, truncated = b"", False
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > self.max_bytes:
                        body, truncated = body[: self.max_bytes], True
                        break
                hdrs = {k: resp.headers[k][:300] for k in KEEP_HEADERS if k in resp.headers}
                names = [c.split("=", 1)[0].strip() for c in resp.headers.get_list("set-cookie")]
                if names:   # cookie NAMES only (they reveal the framework); values may be session tokens
                    hdrs["set-cookie-names"] = ",".join(n for n in names if n)[:300]
                return FetchResult(url, current, resp.status_code, hdrs, resp.headers.get("content-type", ""),
                                   body, truncated, chain, round(time.time() - t0, 3))
            finally:
                resp.close()
        raise FetchBlocked(f"more than {self.max_hops} redirects")

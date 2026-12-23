"""Dashboard security: token sessions, CSRF, rate limiting (#43) and an analyst audit log (#44).

Auth is off on loopback by default (a single analyst on their own machine) and on whenever the
dashboard is reachable from the network (`skywatch serve --host 0.0.0.0` turns it on). With auth:

* Analysts log in at ``/login`` with the dashboard token (``$SKYWATCH_DASHBOARD_TOKEN`` or a
  random token written once to ``<data_dir>/keys/dashboard_token``, mode 0600) and a name for
  the audit trail. The session cookie is HttpOnly, SameSite=Strict, Secure over HTTPS, 12 h.
* CSRF: double-submit token. A readable ``sw_csrf`` cookie must be echoed in ``X-CSRF-Token`` on
  every state-changing request and match the session's token.
* Phone nodes keep working without a session: ``/node``, ``/api/time`` and ``/api/node/event``
  are public, and node events are authenticated by their own HMAC signature.

Always on, with or without auth:

* Same-origin check: a state-changing request whose ``Origin`` is another site is refused (a web
  page you visit cannot drive a dashboard on localhost). Behind a proxy that rewrites ``Host``, list
  the public name in ``$SKYWATCH_ALLOWED_HOSTS``; ``X-Forwarded-Host`` is never trusted.
* Without login, only local names and IP addresses are answered, so a site that re-points its own
  DNS name at 127.0.0.1 (DNS rebinding) gets nothing. ``$SKYWATCH_ALLOWED_HOSTS`` adds names.
* ``--read-only`` (the public demo) answers only the paths in ``READ_ONLY_PATHS`` and changes nothing.
* Rate limiting per client address (token bucket; IPv6 per /64), stricter for login attempts and for
  requests that run the agent, OSINT lookups or image analysis.
* Request size limits, enforced while the body arrives, so nobody can fill the memory.
* Security headers, with a Content-Security-Policy that runs only the scripts shipped in ``static/``.
* API keys can be changed only from this machine when login is off.
* Audit log: every state-changing request and every report or export read is appended to
  ``<data_dir>/audit.jsonl`` with who, what, when and the outcome, hash-chained so edits,
  deletions and reordering are detectable (``skywatch audit --verify``). The newest entry is also
  signed with the installation key (``audit.head``), so cutting off the end or rebuilding the whole
  chain is detected unless the attacker has that key too. Request bodies are never
  logged (they can hold images); only the path, the analyst and the status.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import platform
import secrets
import threading
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# What a read-only demo answers (`--read-only`). Everything else is refused, so a new route stays closed until it is
# listed here. The audit log, settings, uploads and case files are left out on purpose.
READ_ONLY_PATHS = {"/", "/login", "/healthz", "/readyz", "/api/time", "/api/version", "/api/state", "/api/ui/extensions", "/api/auth/session",
                   "/api/feedback/suggest", "/api/nodes/health", "/api/export.geojson", "/api/export.kml",
                   "/api/gnss/timeseries", "/api/gnss/timeseries.csv"}
READ_ONLY_PREFIXES = ("/static/", "/api/reports/")
READ_ONLY_POSTS = {"/api/fusion/rerun", "/api/auth/login", "/api/auth/logout"}   # a rerun is only a preview there
GENESIS = "0" * 64
SESSION_TTL_S = 12 * 3600
PUBLIC_PATHS = {"/login", "/api/auth/login", "/api/auth/session", "/api/time", "/node", "/api/node/event",
                "/healthz", "/readyz", "/metrics"}   # /metrics checks its own token (routes/ops.py)
PROBES = {"/healthz", "/readyz"}
UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}
AUDITED_READS = ("/api/reports/", "/api/export", "/api/audit", "/api/photo/artifact/", "/api/osint/artifact/", "/api/osint/case/",
                 "/api/gnss/timeseries")
# requests that cost real CPU, outside API quota or LLM money
EXPENSIVE = ("/api/investigate/", "/api/osint/", "/api/photo/", "/api/verify/", "/api/alerts/test")
MAX_SESSIONS = 1000
STATIC = Path(__file__).parent / "static"


def _body_limit(path: str) -> int:
    if path == "/api/node/event":
        return 128_000
    if path.startswith("/api/auth/"):
        return 16_000
    return 160_000_000 if path == "/api/osint/case" else 30_000_000


def _canonical(d: dict[str, Any]) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


class AuditLog:
    """Append-only, hash-chained JSONL. Each line holds ``prev`` and ``hash`` = sha256(prev + entry).

    With an Ed25519 ``key``, ``audit.head`` beside the log holds the newest sequence number and hash,
    signed. If the log does not match it when opened, it stays as it is, so ``verify`` keeps failing.
    """

    def __init__(self, path: Path, key: Any = None):
        self.path = Path(path)
        self.head_path = self.path.with_suffix(".head")
        self.key = key
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._head, self._seq = GENESIS, 0
        entries, self._torn = self._read()
        if entries:
            self._head, self._seq = str(entries[-1].get("hash")), int(entries[-1].get("seq") or 0)
        self._frozen = False
        if key is not None and self.head_path.exists():
            self._frozen = self._anchor_problem(entries) is not None

    def start_signing(self) -> None:
        """For a log from before signing existed: record in the log itself where the protection starts."""
        if self.key is not None and self._seq and not self.head_path.exists():
            self.append(actor="system", path="audit", detail=f"signing starts here; entries 1 to {self._seq} were not signed")

    def _read(self) -> tuple[list[dict[str, Any]], bool]:
        """(entries, damaged). A line that is not a JSON object, such as one cut off by a crash, is damage."""
        if not self.path.exists():
            return [], False
        out, bad = [], False
        for line in self.path.read_text(errors="replace").split("\n"):
            if line.strip():
                try:
                    e = json.loads(line)
                except ValueError:
                    e = None
                if isinstance(e, dict):
                    out.append(e)
                else:
                    bad = True
        return out, bad

    def _write_head(self) -> None:
        body = {"seq": self._seq, "hash": self._head}
        d = {**body, "sig": base64.b64encode(self.key.sign(b"skywatch-audit-head:" + _canonical(body))).decode()}
        write_private(self.head_path, json.dumps(d))

    def _anchor(self) -> tuple[int, str] | None:
        """The signed (seq, hash), or None if the file is unreadable or not signed by our key."""
        try:
            d = json.loads(self.head_path.read_text())
            body = {"seq": d["seq"], "hash": d["hash"]}
            self.key.public_key().verify(base64.b64decode(d["sig"]), b"skywatch-audit-head:" + _canonical(body))
            return int(d["seq"]), str(d["hash"])
        except Exception:  # noqa: BLE001 - any failure means the same thing: do not trust it
            return None

    def _anchor_problem(self, entries: list[dict[str, Any]], anchor: tuple[int, str] | None = None) -> str | None:
        anchor = anchor or self._anchor()
        if anchor is None:
            return "the signed head is damaged or was signed by another key"
        seq, head = anchor
        if seq < 1 or len(entries) < seq or entries[seq - 1].get("hash") != head:
            return "entries were removed or the chain was rebuilt (signed head does not match)"
        return None

    def append(self, **entry: Any) -> dict[str, Any]:
        with self._lock:
            e = {"seq": self._seq + 1, "ts": round(time.time(), 3), **entry, "prev": self._head}
            e["hash"] = hashlib.sha256(_canonical(e)).hexdigest()
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "ab") as f:
                size = os.fstat(fd).st_size
                lead = b"\n" if size and os.pread(fd, 1, size - 1) != b"\n" else b""   # after a torn line
                f.write(lead + json.dumps(e, ensure_ascii=False).encode("utf-8", "replace") + b"\n")
                f.flush()
                os.fsync(fd)
            self._head, self._seq = e["hash"], e["seq"]
            if self.key is not None and not self._frozen:
                self._write_head()
            return e

    def entries(self, limit: int | None = None) -> list[dict[str, Any]]:
        lines = self._read()[0]
        return lines[-limit:] if limit else lines

    def verify(self) -> dict[str, Any]:
        signed = self.key is not None and self.head_path.exists()
        anchor = self._anchor() if signed else None   # before the log: the server may append in between
        entries, damaged = self._read()
        prev, n = GENESIS, 0
        for e in entries:
            n += 1
            body = {k: v for k, v in e.items() if k != "hash"}
            if e.get("prev") != prev or e.get("seq") != n:
                return {"ok": False, "entries": n, "broken_at": e.get("seq"), "reason": "chain link or sequence mismatch"}
            if hashlib.sha256(_canonical(body)).hexdigest() != e.get("hash"):
                return {"ok": False, "entries": n, "broken_at": e.get("seq"), "reason": "entry was modified"}
            prev = e["hash"]
        if damaged:
            return {"ok": False, "entries": n, "broken_at": None, "reason": "a line is not readable JSON"}
        if signed and (why := self._anchor_problem(entries, anchor)):
            return {"ok": False, "entries": n, "broken_at": None, "reason": why}
        out = {"ok": True, "entries": n, "head": prev}
        return {**out, "anchored": signed} if self.key is not None else out


def write_private(path: Path, text: str) -> None:
    """Replace ``path`` atomically with a file only its owner can read."""
    path = path.resolve()
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(text)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def client_key(host: str) -> str:
    """Rate-limit key: one IPv6 customer owns at least a /64, so count that as one client."""
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return host
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network((int(ip) >> 64 << 64, 64)))
    return str(ip)


class RateLimiter:
    """Token bucket per key: ``rate`` requests per ``per`` seconds, bursts up to ``rate``."""

    def __init__(self, rate: int, per: float):
        self.rate, self.per = float(rate), per
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            if len(self._b) >= 10_000 and key not in self._b:   # forget idle clients, then the longest idle
                self._b = {k: v for k, v in self._b.items() if now - v[1] < self.per}
                for k in sorted(self._b, key=lambda k: self._b[k][1])[:max(0, len(self._b) - 9_000)]:
                    del self._b[k]
            tokens, last = self._b.get(key, (self.rate, now))
            tokens = min(self.rate, tokens + (now - last) * self.rate / self.per)
            if tokens >= 1:
                self._b[key] = (tokens - 1, now)
                return True, 0.0
            self._b[key] = (tokens, now)
            return False, (1 - tokens) * self.per / self.rate


@dataclass
class Session:
    sid: str
    csrf: str
    analyst: str
    expires: float


@dataclass
class Security:
    data_dir: Path
    auth: bool
    token: str = ""
    sessions: dict[str, Session] = field(default_factory=dict)
    general: RateLimiter = field(default_factory=lambda: RateLimiter(300, 60))
    login: RateLimiter = field(default_factory=lambda: RateLimiter(8, 300))
    nodes: RateLimiter = field(default_factory=lambda: RateLimiter(1200, 60))
    expensive: RateLimiter = field(default_factory=lambda: RateLimiter(30, 60))
    signing_key: Any = None   # Ed25519, signs the head of the audit log
    allowed_hosts: frozenset[str] = field(default_factory=lambda: frozenset(
        h.strip().lower() for h in os.environ.get("SKYWATCH_ALLOWED_HOSTS", "").split(",") if h.strip()))
    read_only: bool = False
    audit: AuditLog = field(init=False)

    def __post_init__(self) -> None:
        self.audit = AuditLog(self.data_dir / "audit.jsonl", self.signing_key)
        self.audit.start_signing()
        if self.auth and not self.token:
            self.token = load_or_create_token(self.data_dir)

    # -- sessions
    def login_ok(self, token: str) -> bool:
        return bool(self.token) and hmac.compare_digest(token.encode(), self.token.encode())

    def new_session(self, analyst: str) -> Session:
        s = Session(secrets.token_urlsafe(32), secrets.token_urlsafe(24), analyst, time.time() + SESSION_TTL_S)
        now = time.time()
        for old in [x for x in list(self.sessions.values()) if x.expires < now]:
            self.sessions.pop(old.sid, None)
        while len(self.sessions) >= MAX_SESSIONS:
            self.sessions.pop(next(iter(self.sessions)), None)
        self.sessions[s.sid] = s
        return s

    def session(self, sid: str | None) -> Session | None:
        s = self.sessions.get(sid or "")
        if s and s.expires < time.time():
            self.sessions.pop(s.sid, None)
            return None
        return s


def load_or_create_token(data_dir: Path) -> str:
    env = os.environ.get("SKYWATCH_DASHBOARD_TOKEN", "").strip()
    if env:
        return env
    p = Path(data_dir) / "keys" / "dashboard_token"
    if p.exists():
        return p.read_text().strip()
    p.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_urlsafe(24)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(tok + "\n")
    return tok


def _same_origin(headers: dict[str, str], allowed: frozenset[str] = frozenset()) -> bool:
    origin = headers.get("origin")
    if not origin or origin == "null":
        return origin != "null"   # no Origin (curl, sensor nodes) is fine; an opaque "null" origin is not
    netloc = urlsplit(origin).netloc.lower()
    return netloc == headers.get("host", "").lower() or netloc in allowed


def _local_host(host: str, allowed: frozenset[str]) -> bool:
    """True for names an outside DNS server cannot point here: localhost, IPs, this machine, the allow list."""
    host = host.lower()
    name = host[1:].split("]")[0] if host.startswith("[") else host.rsplit(":", 1)[0]
    name = name.rstrip(".")
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        me = platform.node().lower()
        return name in {"localhost", me, f"{me}.local"} or name.endswith(".localhost") or bool({name, host} & allowed)


def _remote(client: str) -> bool:
    try:
        ip = ipaddress.ip_address(client.split("%")[0])
    except ValueError:
        return False   # a local Unix socket has no address
    return not (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


_BASE_CSP = {"default-src": "'none'", "base-uri": "'none'", "form-action": "'self'", "frame-ancestors": "'none'"}
_PAGES = {"/": "index.html", "/node": "node.html", "/login": "login.html"}


class _InlineScripts(HTMLParser):
    """Collects the text of every ``<script>`` without a ``src``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.found: list[str] = []
        self._inside = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script" and "src" not in dict(attrs):
            self._inside = True
            self.found.append("")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._inside = False

    def handle_data(self, data: str) -> None:
        if self._inside:
            self.found[-1] += data


def _csp(path: str) -> str:
    """Policy for a page. Inline scripts are allowed by hash, read from the file that is being served."""
    d = dict(_BASE_CSP)
    if path in _PAGES:
        page = _InlineScripts()
        page.feed((STATIC / _PAGES[path]).read_text(encoding="utf-8"))
        hashes = " ".join("'sha256-" + base64.b64encode(hashlib.sha256(x.encode()).digest()).decode() + "'" for x in page.found)
        d |= {"script-src": f"'self' {hashes}", "connect-src": "'self'", "img-src": "'self' data: blob:",
              "style-src": "'self' 'unsafe-inline'"}   # the pages use style attributes throughout
        if path == "/":
            d["img-src"] += " https://tile.openstreetmap.org"
    elif path == "/api/docs":   # Swagger UI: FastAPI's own page, loaded from its CDN
        cdn = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/"
        d |= {"script-src": f"'unsafe-inline' {cdn}", "style-src": f"'unsafe-inline' {cdn}", "connect-src": "'self'",
              "img-src": "data: https://fastapi.tiangolo.com"}
    return "; ".join(f"{k} {v}" for k, v in d.items())


class _TooLarge(Exception):
    pass


class Harden:
    """Outermost layer: stops oversized bodies as they arrive and adds the security headers."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path, limit, got = scope["path"], _body_limit(scope["path"]), 0
        started = refused = False

        async def out(message: Any) -> None:
            nonlocal started
            if refused:
                return   # the 413 already went out
            if message["type"] == "http.response.start":
                started = True
                have = {k.lower() for k, _ in message.get("headers", [])}
                extra = {"content-security-policy": _csp(path), "x-content-type-options": "nosniff", "x-frame-options": "DENY",
                         # the origin (never the path) goes out because OpenStreetMap's tile servers require a Referer
                         "referrer-policy": "strict-origin-when-cross-origin",
                         "cross-origin-opener-policy": "same-origin", "cross-origin-resource-policy": "same-origin",
                         "permissions-policy": "camera=(), microphone=({0}), geolocation=({0})".format("self" if path == "/node" else "")}
                if path.startswith("/api/"):
                    extra["cache-control"] = "no-store"
                message = {**message, "headers": [*message.get("headers", []),
                                                  *((k.encode(), v.encode()) for k, v in extra.items() if k.encode() not in have)]}
            await send(message)

        async def refuse() -> None:
            nonlocal refused
            if not started:
                body = b'{"detail":"request too large"}'
                await out({"type": "http.response.start", "status": 413,
                           "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                       (b"connection", b"close")]})
                await out({"type": "http.response.body", "body": body})
            refused = True

        async def limited() -> Any:
            nonlocal got
            message = await receive()
            if message["type"] == "http.request":
                got += len(message.get("body", b""))
                if got > limit:
                    await refuse()
                    raise _TooLarge
            return message

        length = dict(scope["headers"]).get(b"content-length", b"0")
        if not length.isdigit() or int(length[:20]) > limit:
            return await refuse()
        try:
            await self.app(scope, limited, out)
        except Exception:
            if not refused:
                raise


def install(app: Any, sec: Security) -> None:
    from fastapi import Request
    from fastapi.responses import JSONResponse, RedirectResponse

    app.state.security = sec

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path, method = request.url.path, request.method
        client = request.client.host if request.client else "?"
        headers = {k.lower(): v for k, v in request.headers.items()}

        def refuse(status: int, detail: str, actor: str = "?", log: bool = True) -> JSONResponse:
            if log:
                sec.audit.append(actor=actor, ip=client, method=method, path=path, status=status, detail=detail)
            return JSONResponse({"detail": detail}, status_code=status)

        if path in PROBES and method in ("GET", "HEAD"):   # answers yes or no only, whatever name or address asks
            return await call_next(request)
        limiter = sec.login if path == "/api/auth/login" else sec.nodes if path == "/api/node/event" else sec.general
        ok, wait = limiter.allow(client_key(client))
        if ok and method in UNSAFE and path.startswith(EXPENSIVE):
            ok, wait = sec.expensive.allow(client_key(client))
        if not ok:
            return JSONResponse({"detail": "rate limit exceeded"}, status_code=429,
                                headers={"Retry-After": str(max(1, round(wait)))})
        # Sensor nodes may use any name for the server; they send no Origin, unlike a web page.
        node_call = path in ("/api/node/event", "/api/time") and "origin" not in headers
        if not sec.auth and not node_call and not _local_host(headers.get("host", ""), sec.allowed_hosts):
            return refuse(421, "unknown host name; add it to SKYWATCH_ALLOWED_HOSTS or turn on login", log=method in UNSAFE)
        if sec.read_only and not (path in READ_ONLY_POSTS if method in UNSAFE else
                                  path in READ_ONLY_PATHS or path.startswith(READ_ONLY_PREFIXES)):
            return refuse(403, "this is a read-only demo", log=False)
        if method in UNSAFE and not _same_origin(headers, sec.allowed_hosts):
            return refuse(403, "cross-origin request refused")
        if not sec.auth and method in UNSAFE and path.startswith("/api/settings/") and _remote(client):
            return refuse(403, "with login off, settings can only be changed on the machine running SKYWATCH")
        sess = sec.session(request.cookies.get("sw_session"))
        if sec.auth and path not in PUBLIC_PATHS and not path.startswith("/static/login"):
            if sess is None:
                if method == "GET" and not path.startswith("/api/"):
                    return RedirectResponse("/login", status_code=303)
                return JSONResponse({"detail": "login required"}, status_code=401)
            if method in UNSAFE and not hmac.compare_digest(headers.get("x-csrf-token", "").encode(), sess.csrf.encode()):
                return refuse(403, "CSRF token missing or wrong", sess.analyst)
        t, status = time.perf_counter(), 500   # a crash is logged as a 500 too
        try:
            resp = await call_next(request)
            status = resp.status_code
            return resp
        finally:
            if sec.read_only:
                pass   # nothing can change, and a public page has no analysts: do not keep a list of its visitors
            elif (method in UNSAFE and path != "/api/node/event") or (method in ("GET", "HEAD") and path.startswith(AUDITED_READS)):
                actor = sess.analyst if sess else ("local" if not sec.auth else "anonymous")
                detail = getattr(request.state, "audit_detail", None)
                sec.audit.append(actor=actor, ip=client, method=method, path=path, status=status,
                                 ms=round((time.perf_counter() - t) * 1000, 1), **({"detail": detail} if detail else {}))

    app.add_middleware(Harden)

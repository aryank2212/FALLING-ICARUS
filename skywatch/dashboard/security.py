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
  page you visit cannot drive a dashboard on localhost).
* Rate limiting per client address (token bucket), stricter for login attempts.
* Audit log: every state-changing request and every report or export read is appended to
  ``<data_dir>/audit.jsonl`` with who, what, when and the outcome, hash-chained so edits,
  deletions and reordering are detectable (``skywatch audit --verify``). Request bodies are never
  logged (they can hold images); only the path, the analyst and the status.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

GENESIS = "0" * 64
SESSION_TTL_S = 12 * 3600
PUBLIC_PATHS = {"/login", "/api/auth/login", "/api/auth/session", "/api/time", "/node", "/api/node/event"}
UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}
AUDITED_READS = ("/api/reports/", "/api/export", "/api/audit", "/api/photo/artifact/", "/api/osint/artifact/")


def _canonical(d: dict[str, Any]) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


class AuditLog:
    """Append-only, hash-chained JSONL. Each line holds ``prev`` and ``hash`` = sha256(prev + entry)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._head, self._seq = GENESIS, 0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    self._head, self._seq = e["hash"], e["seq"]

    def append(self, **entry: Any) -> dict[str, Any]:
        with self._lock:
            e = {"seq": self._seq + 1, "ts": round(time.time(), 3), **entry, "prev": self._head}
            e["hash"] = hashlib.sha256(_canonical(e)).hexdigest()
            with self.path.open("a") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._head, self._seq = e["hash"], e["seq"]
            return e

    def entries(self, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]
        return lines[-limit:] if limit else lines

    def verify(self) -> dict[str, Any]:
        prev, n = GENESIS, 0
        for e in self.entries():
            n += 1
            body = {k: v for k, v in e.items() if k != "hash"}
            if e.get("prev") != prev or e.get("seq") != n:
                return {"ok": False, "entries": n, "broken_at": e.get("seq"), "reason": "chain link or sequence mismatch"}
            if hashlib.sha256(_canonical(body)).hexdigest() != e.get("hash"):
                return {"ok": False, "entries": n, "broken_at": e.get("seq"), "reason": "entry was modified"}
            prev = e["hash"]
        return {"ok": True, "entries": n, "head": prev}


class RateLimiter:
    """Token bucket per key: ``rate`` requests per ``per`` seconds, bursts up to ``rate``."""

    def __init__(self, rate: int, per: float):
        self.rate, self.per = float(rate), per
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._b.get(key, (self.rate, now))
            tokens = min(self.rate, tokens + (now - last) * self.rate / self.per)
            if tokens >= 1:
                self._b[key] = (tokens - 1, now)
                return True, 0.0
            self._b[key] = (tokens, now)
            if len(self._b) > 10_000:  # forget idle clients
                self._b = {k: v for k, v in self._b.items() if now - v[1] < self.per}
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
    audit: AuditLog = field(init=False)

    def __post_init__(self) -> None:
        self.audit = AuditLog(self.data_dir / "audit.jsonl")
        if self.auth and not self.token:
            self.token = load_or_create_token(self.data_dir)

    # -- sessions
    def login_ok(self, token: str) -> bool:
        return bool(self.token) and hmac.compare_digest(token.encode(), self.token.encode())

    def new_session(self, analyst: str) -> Session:
        s = Session(secrets.token_urlsafe(32), secrets.token_urlsafe(24), analyst, time.time() + SESSION_TTL_S)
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


def _same_origin(headers: dict[str, str]) -> bool:
    origin = headers.get("origin")
    if not origin or origin == "null":
        return origin != "null"   # no Origin (curl, tests) is fine; an opaque "null" origin is not
    host = headers.get("x-forwarded-host") or headers.get("host", "")
    return urlsplit(origin).netloc.lower() == host.lower()


def install(app: Any, sec: Security) -> None:
    from fastapi import Request
    from fastapi.responses import JSONResponse, RedirectResponse

    app.state.security = sec

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path, method = request.url.path, request.method
        client = request.client.host if request.client else "?"
        headers = {k.lower(): v for k, v in request.headers.items()}
        limiter = sec.login if path == "/api/auth/login" else sec.nodes if path == "/api/node/event" else sec.general
        ok, wait = limiter.allow(f"{client}:{id(limiter)}")
        if not ok:
            return JSONResponse({"detail": "rate limit exceeded"}, status_code=429,
                                headers={"Retry-After": str(max(1, round(wait)))})
        if method in UNSAFE and path != "/api/node/event" and not _same_origin(headers):
            sec.audit.append(actor="?", ip=client, method=method, path=path, status=403, detail="cross-origin request refused")
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        sess = sec.session(request.cookies.get("sw_session"))
        if sec.auth and path not in PUBLIC_PATHS and not path.startswith("/static/login"):
            if sess is None:
                if method == "GET" and not path.startswith("/api/"):
                    return RedirectResponse("/login", status_code=303)
                return JSONResponse({"detail": "login required"}, status_code=401)
            if method in UNSAFE and not hmac.compare_digest(headers.get("x-csrf-token", ""), sess.csrf):
                sec.audit.append(actor=sess.analyst, ip=client, method=method, path=path, status=403, detail="CSRF token missing or wrong")
                return JSONResponse({"detail": "CSRF token missing or wrong"}, status_code=403)
        t = time.perf_counter()
        resp = await call_next(request)
        if (method in UNSAFE and path != "/api/node/event") or (method == "GET" and path.startswith(AUDITED_READS)):
            actor = sess.analyst if sess else ("local" if not sec.auth else "anonymous")
            sec.audit.append(actor=actor, ip=client, method=method, path=path, status=resp.status_code,
                             ms=round((time.perf_counter() - t) * 1000, 1))
        return resp

"""Login, logout, session info and the analyst audit log (see dashboard/security.py)."""

from __future__ import annotations

import re
from typing import Any

from fastapi import HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import RouteContext

_NAME = re.compile(r"^[\w .'-]{1,40}$", re.UNICODE)


class LoginReq(BaseModel):
    token: str = Field(min_length=1, max_length=200)
    analyst: str = Field(default="analyst", max_length=40)


def register(app: Any, ctx: RouteContext) -> None:
    from ..app import STATIC
    from ..security import SESSION_TTL_S

    def sec() -> Any:
        return app.state.security

    @app.get("/login", response_model=None)
    def login_page() -> FileResponse:
        return FileResponse(STATIC / "login.html")

    @app.post("/api/auth/login")
    def login(req: LoginReq, request: Request) -> JSONResponse:
        s = sec()
        client = request.client.host if request.client else "?"
        if not s.auth:
            return JSONResponse({"auth": False, "detail": "auth is off on this dashboard"})
        if not _NAME.match(req.analyst.strip() or "x"):
            raise HTTPException(400, "analyst name: letters, digits, space, . ' - only")
        if not s.login_ok(req.token):
            s.audit.append(actor=req.analyst.strip() or "?", ip=client, method="LOGIN", path="/api/auth/login",
                           status=401, detail="wrong token")
            raise HTTPException(401, "wrong token")
        sess = s.new_session(req.analyst.strip() or "analyst")
        s.audit.append(actor=sess.analyst, ip=client, method="LOGIN", path="/api/auth/login", status=200, detail="session started")
        secure = request.url.scheme == "https"
        r = JSONResponse({"auth": True, "analyst": sess.analyst})
        r.set_cookie("sw_session", sess.sid, max_age=SESSION_TTL_S, httponly=True, samesite="strict", secure=secure)
        r.set_cookie("sw_csrf", sess.csrf, max_age=SESSION_TTL_S, httponly=False, samesite="strict", secure=secure)
        return r

    @app.post("/api/auth/logout")
    def logout(request: Request) -> JSONResponse:
        s = sec()
        sess = s.session(request.cookies.get("sw_session"))
        if sess:
            s.sessions.pop(sess.sid, None)
        r = JSONResponse({"ok": True})
        r.delete_cookie("sw_session")
        r.delete_cookie("sw_csrf")
        return r

    @app.get("/api/auth/session")
    def session(request: Request) -> dict[str, Any]:
        s = sec()
        sess = s.session(request.cookies.get("sw_session"))
        return {"auth_enabled": s.auth, "authenticated": bool(sess) or not s.auth,
                "analyst": sess.analyst if sess else (None if s.auth else "local")}

    @app.get("/api/audit")
    def audit(limit: int = Query(200, ge=1, le=5000)) -> dict[str, Any]:
        return {"entries": sec().audit.entries(limit), "verify": sec().audit.verify()}

"""Verification desk: domains, links, web archives, media and public posts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse

from . import RouteContext
from ._http import opt_text, read_json, text


def register(app: Any, ctx: RouteContext) -> None:
    state = ctx.state

    verify_dir = state.data_dir / "verify"

    def _save_media(b64: str) -> Path:
        import base64
        import binascii
        import hashlib
        try:
            data = base64.b64decode(b64.split(",")[-1], validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "image_b64 is not valid base64") from None
        if not ctx.is_image(data):
            raise HTTPException(415, "JPEG, PNG or WebP only")
        up = verify_dir / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        ext = ".jpg" if data[:3] == b"\xff\xd8\xff" else ".png" if data[:4] == b"\x89PNG" else ".webp"
        p = up / f"{hashlib.sha256(data).hexdigest()[:16]}{ext}"
        p.write_bytes(data)
        return p

    def _artifact_urls(paths: list[str]) -> list[str]:
        root = verify_dir.resolve()
        out = []
        for a in paths:
            p = Path(a).resolve()
            if root in p.parents and p.parent.parent == root:
                out.append(f"/api/osint/artifact/{p.parent.name}/{p.name}")
        return out

    @app.post("/api/osint/domain")
    async def osint_domain(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ...osint.domain import domain_report
        b = await read_json(req, 10_000)
        try:
            rep = await run_in_threadpool(domain_report, text(b, "domain", 300), None, bool(b.get("ct", True)))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return rep.to_dict()

    @app.post("/api/osint/link")
    async def osint_link(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ...osint.links import analyze
        b = await read_json(req, 10_000)
        return (await run_in_threadpool(analyze, text(b, "url", 2000), bool(b.get("fetch", True)))).to_dict()

    @app.post("/api/osint/archive")
    async def osint_archive(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ...osint.archive import archive_report
        b = await read_json(req, 10_000)
        try:
            rep = await run_in_threadpool(archive_report, text(b, "url", 2000), None, opt_text(b, "when", 14))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return rep.to_dict()

    @app.post("/api/osint/media")
    async def osint_media(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ...osint.forensics import analyze_forensics
        from ...osint.provenance import analyze_provenance
        b = await read_json(req)
        path = _save_media(text(b, "image_b64", 29_000_000))
        out = verify_dir / path.stem
        try:
            prov = await run_in_threadpool(analyze_provenance, path)
            fx = await run_in_threadpool(analyze_forensics, path, out)
        except Exception as e:  # noqa: BLE001 - malformed images raise many PIL error types
            raise HTTPException(400, f"cannot analyse image: {type(e).__name__}") from e
        d: dict[str, Any] = {"provenance": prov.to_dict(), "forensics": fx.to_dict()}
        d["artifact_urls"] = _artifact_urls(list(fx.artifacts.values()))
        return d

    @app.post("/api/osint/post")
    async def osint_post(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ...osint.post import verify_post
        b = await read_json(req)
        url = text(b, "url", 2000)
        media = [_save_media(b["image_b64"])] if isinstance(b.get("image_b64"), str) and b["image_b64"] else []
        rep = await run_in_threadpool(verify_post, url, media, opt_text(b, "claimed_time", 40),
                                      opt_text(b, "claimed_place", 200), None, verify_dir)
        d = rep.to_dict()
        d["artifact_urls"] = _artifact_urls([a for m in rep.media for a in (m.get("forensics") or {}).get("artifacts", {}).values()])
        return d

    @app.get("/api/osint/artifact/{case}/{name}")
    def osint_artifact(case: str, name: str) -> FileResponse:
        if not (case.isalnum() and name.replace(".", "").replace("_", "").replace("-", "").isalnum()):
            raise HTTPException(400, "bad path")
        p = (verify_dir / case / name).resolve()
        if not p.is_file() or verify_dir.resolve() not in p.parents or p.suffix not in (".png", ".jpg", ".json"):
            raise HTTPException(404, "not found")
        return FileResponse(p)

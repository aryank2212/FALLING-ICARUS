"""Photo OSINT: privacy cleaning and place finding for an uploaded image."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse

from ...agent.brain import make_brain
from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    state = ctx.state

    photos_dir = state.data_dir / "photos"

    async def _upload(req: Request) -> tuple[dict[str, Any], Path, Any]:
        import base64
        import hashlib

        from ...agent.photo import PhotoSettings
        raw = await req.body()
        if len(raw) > 30_000_000:
            raise HTTPException(413, "image too large (max ~20 MB)")
        try:
            b = json.loads(raw)
            data = base64.b64decode(str(b.get("image_b64", "")).split(",")[-1], validate=True)
        except (AttributeError, RecursionError, ValueError):
            raise HTTPException(400, "send JSON with image_b64") from None
        if not ctx.is_image(data):
            raise HTTPException(415, "JPEG, PNG or WebP only")
        sha = hashlib.sha256(data).hexdigest()
        up = photos_dir / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        path = up / f"{sha[:16]}.img"  # never trust the client filename for paths
        path.write_bytes(data)
        return b, path, PhotoSettings.from_dict(b.get("settings"))

    @app.post("/api/photo/clean")
    async def photo_clean(req: Request) -> dict[str, Any]:
        import base64
        import io

        from ...imaging.clean import privacy_clean, save_export
        from ...imaging.core import load
        b, path, st = await _upload(req)
        try:
            im, md = load(path)
        except Exception as e:
            raise HTTPException(400, f"cannot read image: {type(e).__name__}") from e
        regions = [(r["x0"], r["y0"], r["x1"], r["y1"]) for r in (b.get("regions") or [])
                   if all(isinstance(r.get(k), (int, float)) and 0 <= r[k] <= 1 for k in ("x0", "y0", "x1", "y1"))]
        people = str(b.get("people")) if b.get("people") in ("off", "heads", "full") else "off"
        from ...imaging.clean import PeopleDetectorUnavailable
        try:
            r = privacy_clean(im, list(md.fields), regions, blur_faces=st.blur_faces_export, people=people)
        except PeopleDetectorUnavailable as e:
            raise HTTPException(400, str(e)) from e
        buf = io.BytesIO()
        kept = save_export(r, buf, md.raw_gps_ifd, keep_gps=not st.strip_gps_export)
        return {"image_b64": base64.b64encode(buf.getvalue()).decode(), "faces_blurred": r.faces_blurred,
                "regions_blurred": r.regions_blurred, "metadata_removed": r.metadata_removed,
                "gps_present": md.has_gps, "gps_kept": kept, "settings": st.__dict__}

    @app.post("/api/photo/investigate")
    async def photo_investigate(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ...agent.photo import investigate_photo
        b, path, st = await _upload(req)
        caps = [str(c)[:4000] for c in (b.get("captions") or []) if str(c).strip()][:10]
        try:
            brain = make_brain(ctx.brain_kind)
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e
        case_dir = photos_dir / path.stem
        rep = await run_in_threadpool(investigate_photo, path, caps, brain, False, case_dir, 20, st, state.signing_key)
        d = rep.to_dict()
        d["artifact_urls"] = [f"/api/photo/artifact/{path.stem}/{Path(a).name}" for a in rep.artifacts]
        return d

    @app.get("/api/photo/artifact/{case}/{name}")
    def photo_artifact(case: str, name: str) -> FileResponse:
        if not (case.isalnum() and name.replace(".", "").replace("_", "").replace("-", "").isalnum()):
            raise HTTPException(400, "bad path")
        p = (photos_dir / case / name).resolve()
        if not p.is_file() or photos_dir.resolve() not in p.parents or p.suffix not in (".jpg", ".md", ".json"):
            raise HTTPException(404, "not found")
        return FileResponse(p)

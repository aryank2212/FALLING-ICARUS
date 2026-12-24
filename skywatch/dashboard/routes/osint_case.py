"""OSINT workbench API (#57): investigate anything, then let an agent reason over the evidence.

* ``POST /api/osint/case``            text (links, domains, IPs, captions), files (base64 images/videos),
                                       claimed place/time, scene declaration, options -> evidence board
* ``POST /api/osint/case/{id}/agent`` run the case agent (brain: auto | claude | gemini | ollama | scripted)
* ``GET  /api/osint/case/{id}``       stored case (and agent report, if any)
* ``GET  /api/osint/cases``           recent cases
* ``GET  /api/osint/case/{id}/file/{name}`` analysis copies (faces blurred), keyframes, ELA/noise maps
* ``GET  /api/osint/brains``          which reasoning models are available here and what each needs
* ``POST /api/osint/sunband``         where the sun had a given elevation at a UTC time (shadow -> places)

Uploaded originals are stored for analysis but never served back; only analysis artifacts are.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import RouteContext

MAX_BODY = 160_000_000          # ~120 MB of media after base64
MAX_FILES = 8
CASE_ID = re.compile(r"^CASE-[0-9a-f]{10}$")
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
SERVE_SUFFIX = {".jpg", ".png"}


class SunBandReq(BaseModel):
    utc: dt.datetime
    elevation_deg: float = Field(gt=0, lt=90)
    tol_deg: float = Field(default=1.5, gt=0, le=10)
    shadow_azimuth_deg: float | None = Field(default=None, ge=0, le=360)


def _media_ok(data: bytes) -> bool:
    from ...osint.video import is_video
    return (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
            or is_video(data[:16]))


def register(app: Any, ctx: RouteContext) -> None:
    cases_dir = ctx.data_dir / "cases"

    def case_dir(case_id: str) -> Path:
        if not CASE_ID.match(case_id):
            raise HTTPException(400, "bad case id")
        p = (cases_dir / case_id).resolve()
        if cases_dir.resolve() not in p.parents or not (p / "case.json").exists():
            raise HTTPException(404, "case not found")
        return p

    @app.post("/api/osint/case")
    async def osint_case(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ...osint.case import SCENES, CaseInput, run_case
        raw = await req.body()
        if len(raw) > MAX_BODY:
            raise HTTPException(413, "request too large (about 120 MB of media at most)")
        try:
            b = json.loads(raw)
        except json.JSONDecodeError:
            raise HTTPException(400, "invalid JSON") from None
        if not isinstance(b, dict):
            raise HTTPException(400, "expected a JSON object")
        text = b.get("text") or ""
        if not isinstance(text, str) or len(text) > 20_000:
            raise HTTPException(400, "'text' must be a string of at most 20000 characters")
        scene = b.get("scene", "unsure")
        if scene not in SCENES:
            raise HTTPException(400, f"'scene' must be one of {list(SCENES)}")
        files = b.get("files") or []
        if not isinstance(files, list) or len(files) > MAX_FILES:
            raise HTTPException(400, f"'files' must be a list of at most {MAX_FILES}")
        up = cases_dir / "_uploads"
        up.mkdir(parents=True, exist_ok=True)
        stored: list[tuple[Path, str]] = []
        for f in files:
            if not isinstance(f, dict) or not isinstance(f.get("b64"), str):
                raise HTTPException(400, "each file needs {name, b64}")
            try:
                data = base64.b64decode(f["b64"].split(",")[-1], validate=True)
            except (binascii.Error, ValueError):
                raise HTTPException(400, "file is not valid base64") from None
            if not _media_ok(data):
                raise HTTPException(415, "JPEG, PNG, WebP or common video formats only")
            name = str(f.get("name") or "upload")[:120]
            ext = Path(name).suffix.lower()[:6] if re.fullmatch(r"\.[a-z0-9]{2,5}", Path(name).suffix.lower()) else ".bin"
            p = up / f"{hashlib.sha256(data).hexdigest()[:20]}{ext}"
            p.write_bytes(data)
            stored.append((p, name))
        if not text.strip() and not stored:
            raise HTTPException(400, "give some text (links, domains, IPs, a caption) or at least one file")

        def opt(key: str, n: int) -> str | None:
            v = b.get(key)
            if v is None or (isinstance(v, str) and not v.strip()):
                return None
            if not isinstance(v, str) or len(v) > n:
                raise HTTPException(400, f"'{key}' must be a string of at most {n} characters")
            return v.strip()
        shadow = b.get("shadow") if isinstance(b.get("shadow"), dict) else None
        langs = [x for x in (b.get("ocr_langs") or []) if isinstance(x, str) and re.fullmatch(r"[a-z_]{3,12}", x)][:4] or None
        inp = CaseInput(text=text, files=stored, claimed_place=opt("claimed_place", 200), claimed_time=opt("claimed_time", 40),
                        scene=scene, hide_addresses=bool(b.get("hide_addresses", False)), deep=bool(b.get("deep", False)),
                        online=bool(b.get("online", True)), shadow=shadow, ocr_langs=langs)
        try:
            rep = await run_in_threadpool(run_case, inp, cases_dir, None, None, None, ctx.state.signing_key)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        d = rep.to_dict()
        d["file_base"] = f"/api/osint/case/{rep.case_id}/file/"
        return d

    @app.post("/api/osint/case/{case_id}/agent")
    async def osint_case_agent(case_id: str, req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ...agent.brain import make_brain
        from ...agent.case_agent import investigate_case
        p = case_dir(case_id)
        try:
            b = json.loads(await req.body() or b"{}")
        except json.JSONDecodeError:
            b = {}
        kind = str((b or {}).get("brain") or ctx.brain_kind or "auto")
        if kind not in ("auto", "claude", "gemini", "ollama", "scripted"):
            raise HTTPException(400, "brain must be auto, claude, gemini, ollama or scripted")
        case = json.loads((p / "case.json").read_text())
        try:
            brain = make_brain(kind)
        except RuntimeError as e:
            raise HTTPException(409, f"{kind} is not available: {e}") from None
        rep = await run_in_threadpool(investigate_case, case, p, brain, None, 24, ctx.state.signing_key,
                                      bool(case.get("inputs", {}).get("online", True)))
        return json.loads((p / "agent_report.json").read_text()) if (p / "agent_report.json").exists() else rep.to_dict()

    @app.get("/api/osint/case/{case_id}")
    def osint_case_get(case_id: str) -> dict[str, Any]:
        p = case_dir(case_id)
        d = json.loads((p / "case.json").read_text())
        if (p / "agent_report.json").exists():
            d["agent_report"] = json.loads((p / "agent_report.json").read_text())
        d["file_base"] = f"/api/osint/case/{case_id}/file/"
        return d

    @app.get("/api/osint/cases")
    def osint_cases() -> list[dict[str, Any]]:
        out = []
        if cases_dir.exists():
            for p in sorted(cases_dir.glob("CASE-*/case.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
                try:
                    d = json.loads(p.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                top = next((c for c in (d.get("location") or {}).get("candidates", []) if c.get("kind") != "claimed"), None)
                out.append({"case_id": d["case_id"], "created_utc": d["created_utc"], "inputs": {k: d["inputs"].get(k) for k in ("files", "urls", "domains", "ips")},
                            "top_location": top["label"] if top else None, "has_agent_report": (p.parent / "agent_report.json").exists()})
        return out

    @app.get("/api/osint/case/{case_id}/file/{name:path}")
    def osint_case_file(case_id: str, name: str) -> FileResponse:
        p = case_dir(case_id)
        parts = name.split("/")
        if not all(SAFE_NAME.match(x) for x in parts) or len(parts) > 2:
            raise HTTPException(400, "bad file name")
        f = (p / name).resolve()
        allowed = (f.name.endswith("_analysis.jpg") or f.name.startswith(("agent_crop_", "frame_"))
                   or f.name.endswith((".ela.png", ".noise.png")))
        if not f.is_file() or p not in f.parents or f.suffix not in SERVE_SUFFIX or not allowed:
            raise HTTPException(404, "not found")
        if f.name.startswith("frame_") and f.suffix == ".jpg":   # raw keyframes may show faces: only blurred copies are served
            raise HTTPException(404, "keyframes are served as their blurred analysis copies")
        return FileResponse(f)

    @app.get("/api/osint/brains")
    def osint_brains() -> dict[str, Any]:
        from ...agent.brain import brain_status
        return brain_status()

    @app.post("/api/osint/sunband")
    def osint_sunband(req: SunBandReq) -> dict[str, Any]:
        from ...osint.geo import sun_band
        if req.utc.tzinfo is None:
            raise HTTPException(400, "utc needs a timezone (e.g. ...Z)")
        try:
            return sun_band(req.utc, req.elevation_deg, req.tol_deg, req.shadow_azimuth_deg)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

"""Analyst dashboard API + static UI.

Endpoints
  GET  /                      dashboard (map, timeline, incidents, reports, replay)
  GET  /node                  phone sensor node (mic + GPS in the browser)
  GET  /api/time              server clock, for node time sync
  GET  /api/state             everything the UI draws (live mode: the last ?hours=, 2 by default)
  POST /api/fusion/rerun      replay with new parameters (decision-only params are instant)
  POST /api/investigate/{id}  queue an agent run; answers with the report if it is quick, else 202 and a job
  GET  /api/reports/{id}      fetch a report (json; ?format=md for markdown)
  POST /api/feedback          confirm / reject / annotate (logged; never auto-applied)
  GET  /api/feedback/suggest  threshold suggestion from analyst labels
  POST /api/node/event        signed node event (see ingest/node_protocol.py)

Bind to 127.0.0.1 by default. Analyst login (token sessions, CSRF) is on whenever the dashboard
is served beyond loopback; rate limiting, same-origin checks and the audit log are always on.
See dashboard/security.py and the threat model.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from ..agent.brain import make_brain
from ..agent.integrity import key_id, load_or_create_key, public_b64, verify_report
from ..fusion.anomaly import IncidentIds, build_incidents
from ..fusion.chaining import build_chains
from ..fusion.feedback import FeedbackLog, suggest_unknown_threshold
from ..fusion.matcher import FusionParams, score_event
from ..ingest.node_protocol import NodeGateway, NodeRejected
from ..live import LiveEngine
from ..pipeline import FusionOutput, decide_live, redecide, run_fusion
from ..storage import Store
from .jobs import InvestigationJobs, dump, write_atomic
from .live_ingest import accept_live_event

STATIC = Path(__file__).parent / "static"
DECISION_ONLY = {"null_prior", "unknown_threshold", "noise_threshold", "noise_override_posterior", "one_to_one", "temperature", "joint_weight",
                 "joint_association", "noise_prior", "noise_posterior", "match_noise_limit"}


class State:
    def __init__(self, world: Any, params: FusionParams, data_dir: Path):
        self.world = world
        self.params = params
        self.data_dir = data_dir
        (data_dir / "reports").mkdir(parents=True, exist_ok=True)
        self.feedback = FeedbackLog(data_dir / "feedback.jsonl")
        # SQLite persistence (storage.py): live node events, incident history, report versions, feedback
        self.store = Store(data_dir / "cases.sqlite")
        self.store.import_legacy(data_dir)
        self.live = getattr(world, "name", None) == "live"
        from ..alerts import AlertConfig, Alerter
        self.alerter = Alerter(AlertConfig.from_env(), data_dir / "alerts.jsonl")
        if self.live:  # a restart must not lose the nodes; the live engine brings back their events
            known = {s.node_id for s in world.stations}
            world.stations.extend(s for s in self.store.stations() if s.node_id not in known)
        # per-installation Ed25519 key for signing agent reports (git-ignored data dir, 0600)
        self.signing_key = load_or_create_key(data_dir / "keys" / "report_signing.pem")
        self.public_key_b64 = public_b64(self.signing_key.public_key())
        self.lock = threading.RLock()
        self.auto: Any = None               # live auto-investigation queue (dashboard/autoinvest.py)
        self.vision: dict[str, Any] = {}   # event_id -> keyframe result (perception/vision_link.py)
        self.gateway = NodeGateway(stations={s.node_id: s for s in world.stations}, data_dir=data_dir)
        self.weather = (getattr(world, "context", None) or {}).get("weather")
        self.params = params.with_weather(self.weather)   # live node events are scored with it too
        # persistent clock beliefs for real nodes; never for synthetic replays (node ids repeat across scenarios)
        from ..fusion.clock_prior import ClockPriors
        self.clock_priors = ClockPriors(data_dir / "calibration.json" if self.live else None)
        # live events go through the engine below, one at a time; only a replay is fused as a whole
        self.out: FusionOutput = run_fusion(world.stations, world.tracks, [] if self.live else world.events, params,
                                            weather=self.weather, initial_offsets=self.clock_priors.initial_offsets())
        self.status: dict[str, str] = {}  # incident anchor event id -> confirmed | rejected
        self.notes: dict[str, list[str]] = {}
        for e in self.feedback.entries():
            if e.get("verdict") in ("confirm", "reject"):
                self.status[e["anchor"]] = "confirmed" if e["verdict"] == "confirm" else "rejected"
            if e.get("note"):
                self.notes.setdefault(e["anchor"], []).append(e["note"])
        self.revision = 0
        self.incident_ids = IncidentIds()
        self.engine: LiveEngine | None = None
        if self.live:
            self.engine = LiveEngine(world, self.out, self.store, self.lock, self.params, on_incident=self._live_incident,
                                     clock_priors=self.clock_priors, status_of=self.status, notes_of=self.notes)
            self.engine.boot()
            self.params = self.engine.params
        self.unstored: dict[str, Any] = {}  # payload digest -> verified event the database could not take (live_ingest.py)
        self.jobs: Any = None               # investigation queue (dashboard/jobs.py), set by create_app

    def touch(self) -> None:
        self.revision += 1

    def _live_incident(self, inc: Any) -> None:
        self.alerter.consider([inc], True)

    def live_tick(self) -> None:
        """Slower follow-up work for the live engine: undelivered alerts, and incidents whose evidence is complete."""
        assert self.engine is not None
        self.alerter.retry_failed()
        if self.auto is not None and self.auto.cfg.enabled:
            with self.lock:
                closed = self.engine.closed_incidents()
            self.auto.consider(closed, True)

    def find_incident(self, incident_id: str) -> Any:
        if self.engine is not None:
            return self.engine.find_incident(incident_id)
        return next((i for i in self.out.incidents if i.incident_id == incident_id), None)

    def snapshot(self, inc: Any) -> tuple[FusionOutput, Any]:
        return self.engine.snapshot(inc) if self.engine is not None else (self.out, self.world)

    def save_report(self, anchor: str, signed: dict[str, Any], md: str) -> None:
        with self.lock:
            self.store.put_report(anchor, signed, md)
            write_atomic(self.report_path(anchor, "md"), md)
            write_atomic(self.report_path(anchor), dump(signed))
            self.report_path(anchor, "verdict.json").unlink(missing_ok=True)   # a new report starts without a verdict

    def refresh_derived(self) -> None:
        self.touch()
        if self.engine is not None:   # maintained event by event; only the analyst's input can change here
            self.engine.analyst_changed()
            return
        o = self.out
        ev = {e.event_id: e for e in self.world.events}
        st = {s.node_id: s for s in o.stations}
        o.incidents = build_incidents(o.results, ev, st)
        self.incident_ids.assign(o.incidents)
        tr = {t.icao24: t for t in self.world.tracks}
        o.chains = build_chains(o.results, tr, o.stations, o.params)
        for inc in o.incidents:
            inc.status = self.status.get(inc.event_ids[0], "open")
            inc.analyst_notes = list(self.notes.get(inc.event_ids[0], []))
        self.store.upsert_incidents(o.incidents)
        self.alerter.consider(o.incidents, self.live)

    def report_path(self, anchor: str, ext: str = "json") -> Path:  # ext: json | md | verdict.json
        safe = "".join(c for c in anchor if c.isalnum() or c in "-_")
        return self.data_dir / "reports" / f"{safe}.{ext}"


def _is_image(data: bytes) -> bool:
    """JPEG, PNG or WebP by magic bytes (a bare RIFF header could be WAV or AVI)."""
    return data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")


def _incident(state: State, incident_id: str):
    inc = state.find_incident(incident_id)
    if inc is None:
        raise HTTPException(404, f"no incident {incident_id}")
    return inc


def create_app(world: Any, params: FusionParams | None = None, data_dir: str | Path = "data/runtime",
               brain_kind: str | None = None, auth: bool | None = None) -> FastAPI:
    """``auth``: require analyst login (token sessions + CSRF). None reads $SKYWATCH_AUTH ("1" = on).
    Same-origin checks, rate limiting and the audit log are always on (dashboard/security.py)."""
    from .security import Security, install
    state = State(world, params or FusionParams(), Path(data_dir))
    state.refresh_derived()
    app = FastAPI(title="SKYWATCH", docs_url="/api/docs")
    app.state.sky = state
    from starlette.middleware.gzip import GZipMiddleware
    app.add_middleware(GZipMiddleware, minimum_size=2000, compresslevel=3)   # live mode reloads a few MB of JSON regularly
    if auth is None:
        auth = os.environ.get("SKYWATCH_AUTH", "") == "1"
    install(app, Security(state.data_dir, auth, signing_key=state.signing_key))
    from .autoinvest import AutoConfig, AutoInvestigator
    state.jobs = InvestigationJobs(state, brain_kind)
    state.auto = AutoInvestigator(state, brain_kind, AutoConfig.from_env())
    if state.engine is not None:
        state.auto.consider(state.engine.closed_incidents(), True)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/node")
    def node_page() -> FileResponse:
        return FileResponse(STATIC / "node.html")

    @app.get("/api/time")
    def server_time() -> dict[str, float]:
        return {"t": time.time()}

    @app.get("/api/state")
    def get_state(hours: float | None = None) -> JSONResponse:
        if state.engine is not None:
            from .live_ingest import live_state
            return JSONResponse(live_state(state, 2.0 if hours is None else hours))
        with state.lock:
            o = state.out
            reports = {p.stem for p in (state.data_dir / "reports").glob("*.json")}
            evs = [{**e.to_dict(), "truth": None} for e in state.world.events]  # never ship truth to the UI by default
            incidents = [{**i.to_dict(), "has_report": i.event_ids[0] in reports} for i in o.incidents]
            payload = {
                **o.to_dict(), "incidents": incidents, "events": evs,
                "tracks": [t.to_dict(max_points=80) for t in state.world.tracks],
                "t_range": [min((e.t_obs for e in state.world.events), default=time.time() - 3600),
                            max((e.t_obs for e in state.world.events), default=time.time())],
                "synthetic": bool(getattr(state.world, "context", {}).get("synthetic")),
            }
        return JSONResponse(payload)

    @app.post("/api/fusion/rerun")
    async def rerun(req: Request) -> dict[str, Any]:
        body = await _body(req, 100_000)
        allowed = {f.name for f in fields(FusionParams)}
        if state.engine is not None:
            from starlette.concurrency import run_in_threadpool

            from .live_ingest import live_rerun
            return await run_in_threadpool(live_rerun, state, body, DECISION_ONLY)
        with state.lock:
            cur = state.out.params.to_dict()
            for k, v in body.items():
                if isinstance(cur.get(k), (bool, int, float)) and (not isinstance(v, (bool, int, float)) or not abs(v) < 1e12):
                    raise HTTPException(400, f"'{k}' must be a finite number")
            # only real changes count, so resending unchanged sliders keeps the instant path
            changes = {k: v for k, v in body.items() if k in allowed and not isinstance(cur.get(k), dict)
                       and v != cur.get(k)}
            p = FusionParams.from_dict({**state.out.params.to_dict(), **changes})
            t = time.perf_counter()
            if set(changes) <= DECISION_ONLY and state.out.scored:
                p = p.with_weather(state.weather)
                state.out.results = redecide(state.out.scored, p)
                state.out.params = p
                mode = "decision-only"
            else:
                # an analyst's temperature/wind setting overrides the observed weather from here on
                wx = {k: changes[k] for k in ("temp_c", "wind_speed_mps", "wind_from_deg") if k in changes}
                if wx:
                    state.weather = {**(state.weather or {}), **wx, "source": "analyst override"}
                state.out = run_fusion(state.world.stations, state.world.tracks, state.world.events, p, weather=state.weather)
                mode = "full"
            state.params = p
            state.refresh_derived()
            return {"mode": mode, "ms": round((time.perf_counter() - t) * 1000, 1), "params": p.to_dict(),
                    "counts": {s: sum(r.status == s for r in state.out.results) for s in ("matched", "unknown", "noise")}}

    @app.post("/api/investigate/{incident_id}")
    def investigate(incident_id: str, wait: float = 10.0) -> JSONResponse:
        """Answers 200 with the signed report if it is ready within ``wait`` seconds (at most 25, below any
        common proxy timeout), otherwise 202 with the job to follow at ``/api/jobs/{job_id}``."""
        with state.lock:
            inc = _incident(state, incident_id)
        try:
            make_brain(brain_kind)   # a missing key is the caller's problem now, not a failed job later
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e
        job = state.jobs.wait(state.jobs.submit(inc), min(max(wait, 0.0), 25.0))
        if job["state"] == "failed":
            raise HTTPException(502, f"investigation failed: {job['error']}")
        if job["state"] != "done":
            return JSONResponse(job, status_code=202, headers={"Location": f"/api/jobs/{job['job_id']}"})
        return JSONResponse(json.loads(state.report_path(inc.event_ids[0]).read_text()))

    @app.get("/api/reports/{incident_id}", response_model=None)
    def get_report(incident_id: str, format: str = "json") -> JSONResponse | PlainTextResponse:
        with state.lock:
            inc = _incident(state, incident_id)
        p = state.report_path(inc.event_ids[0], "md" if format == "md" else "json")
        if not p.exists():
            raise HTTPException(404, "no report yet; POST /api/investigate/{id}")
        if format == "md":
            return PlainTextResponse(p.read_text())
        d = json.loads(p.read_text())
        v = state.report_path(inc.event_ids[0], "verdict.json")
        # The analyst's decision is stored beside the signed report and merged only in this response view.
        d["analyst_verdict"] = json.loads(v.read_text()).get("verdict") if v.exists() else None
        return JSONResponse(d)

    @app.get("/api/reports/{incident_id}/verify")
    def verify_stored_report(incident_id: str) -> dict[str, Any]:
        with state.lock:
            inc = _incident(state, incident_id)
        p = state.report_path(inc.event_ids[0])
        if not p.exists():
            raise HTTPException(404, "no report yet")
        res = verify_report(json.loads(p.read_text()), [state.public_key_b64])
        res["this_installation_key"] = key_id(state.signing_key.public_key())
        return res

    @app.post("/api/feedback")
    async def feedback(req: Request) -> dict[str, Any]:
        b = await _body(req, 100_000)
        verdict = b.get("verdict")
        if verdict not in ("confirm", "reject", "annotate"):
            raise HTTPException(400, "verdict must be confirm | reject | annotate")
        note = str(b.get("note", ""))[:2000]
        with state.lock:
            inc = _incident(state, str(b.get("incident_id", "")))
            anchor = inc.event_ids[0]
            entry = state.feedback.add({"incident_id": inc.incident_id, "anchor": anchor, "verdict": verdict,
                                        "note": note, "label": str(b.get("label", ""))[:80],
                                        "p_unknown": inc.max_p_unknown, "acoustic_class": inc.acoustic_class,
                                        "params": {k: getattr(state.params, k) for k in DECISION_ONLY}})
            state.store.add_feedback(entry)
            if verdict in ("confirm", "reject"):
                state.status[anchor] = "confirmed" if verdict == "confirm" else "rejected"
            if note:
                state.notes.setdefault(anchor, []).append(note)
            state.refresh_derived()
            if verdict != "annotate" and state.report_path(anchor).exists():
                # never edit the signed report: the human decision lives in a sidecar file
                state.report_path(anchor, "verdict.json").write_text(json.dumps(
                    {"verdict": verdict, "note": note, "at": time.time(), "incident_id": inc.incident_id}))
        return entry

    @app.get("/api/feedback/suggest")
    def suggest() -> dict[str, Any]:
        return suggest_unknown_threshold(state.feedback.entries(), state.params.unknown_threshold)

    # ------------------------------------------------------------ photo OSINT
    photos_dir = state.data_dir / "photos"

    async def _upload(req: Request) -> tuple[dict[str, Any], Path, Any]:
        import base64
        import hashlib

        from ..agent.photo import PhotoSettings
        raw = await req.body()
        if len(raw) > 30_000_000:
            raise HTTPException(413, "image too large (max ~20 MB)")
        try:
            b = json.loads(raw)
            data = base64.b64decode(str(b.get("image_b64", "")).split(",")[-1], validate=True)
        except (AttributeError, RecursionError, ValueError):
            raise HTTPException(400, "send JSON with image_b64") from None
        if not _is_image(data):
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

        from ..imaging.clean import privacy_clean, save_export
        from ..imaging.core import load
        b, path, st = await _upload(req)
        try:
            im, md = load(path)
        except Exception as e:
            raise HTTPException(400, f"cannot read image: {type(e).__name__}") from e
        regions = [(r["x0"], r["y0"], r["x1"], r["y1"]) for r in (b.get("regions") or [])
                   if all(isinstance(r.get(k), (int, float)) and 0 <= r[k] <= 1 for k in ("x0", "y0", "x1", "y1"))]
        people = str(b.get("people")) if b.get("people") in ("off", "heads", "full") else "off"
        from ..imaging.clean import PeopleDetectorUnavailable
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

        from ..agent.photo import investigate_photo
        b, path, st = await _upload(req)
        caps = [str(c)[:4000] for c in (b.get("captions") or []) if str(c).strip()][:10]
        try:
            brain = make_brain(brain_kind)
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

    # ------------------------------------------------------------ verification desk (infrastructure + media OSINT)
    verify_dir = state.data_dir / "verify"

    async def _body(req: Request, limit: int = 30_000_000) -> dict[str, Any]:
        raw = await req.body()
        if len(raw) > limit:
            raise HTTPException(413, "request too large")
        try:
            b = json.loads(raw)
        except (ValueError, RecursionError):
            raise HTTPException(400, "invalid JSON") from None
        if not isinstance(b, dict):
            raise HTTPException(400, "expected a JSON object")
        return b

    def _opt_text(b: dict[str, Any], key: str, max_len: int) -> str | None:
        v = b.get(key)
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        if not isinstance(v, str) or len(v) > max_len:
            raise HTTPException(400, f"'{key}' must be a string of at most {max_len} characters")
        return v.strip()

    def _text(b: dict[str, Any], key: str, max_len: int) -> str:
        v = _opt_text(b, key, max_len)
        if v is None:
            raise HTTPException(400, f"'{key}' is required")
        return v

    def _save_media(b64: str) -> Path:
        import base64
        import binascii
        import hashlib
        try:
            data = base64.b64decode(b64.split(",")[-1], validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "image_b64 is not valid base64") from None
        if not _is_image(data):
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

        from ..osint.domain import domain_report
        b = await _body(req, 10_000)
        try:
            rep = await run_in_threadpool(domain_report, _text(b, "domain", 300), None, bool(b.get("ct", True)))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return rep.to_dict()

    @app.post("/api/osint/link")
    async def osint_link(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ..osint.links import analyze
        b = await _body(req, 10_000)
        return (await run_in_threadpool(analyze, _text(b, "url", 2000), bool(b.get("fetch", True)))).to_dict()

    @app.post("/api/osint/archive")
    async def osint_archive(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ..osint.archive import archive_report
        b = await _body(req, 10_000)
        try:
            rep = await run_in_threadpool(archive_report, _text(b, "url", 2000), None, _opt_text(b, "when", 14))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return rep.to_dict()

    @app.post("/api/osint/media")
    async def osint_media(req: Request) -> dict[str, Any]:
        from starlette.concurrency import run_in_threadpool

        from ..osint.forensics import analyze_forensics
        from ..osint.provenance import analyze_provenance
        b = await _body(req)
        path = _save_media(_text(b, "image_b64", 29_000_000))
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

        from ..osint.post import verify_post
        b = await _body(req)
        url = _text(b, "url", 2000)
        media = [_save_media(b["image_b64"])] if isinstance(b.get("image_b64"), str) and b["image_b64"] else []
        rep = await run_in_threadpool(verify_post, url, media, _opt_text(b, "claimed_time", 40),
                                      _opt_text(b, "claimed_place", 200), None, verify_dir)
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

    @app.post("/api/node/event")
    async def node_event(req: Request) -> dict[str, Any]:
        raw = await req.body()
        if len(raw) > 128_000:
            raise HTTPException(413, "payload too large")
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            raise HTTPException(400, "invalid JSON") from None
        if state.engine is not None:
            from starlette.concurrency import run_in_threadpool
            return await run_in_threadpool(accept_live_event, state, payload, getattr(app.state, "vision_detector", None))
        with state.lock:
            try:
                ev, st = state.gateway.verify(payload)
            except NodeRejected as e:
                raise HTTPException(403, f"rejected: {e}") from e
            if st.node_id not in {s.node_id for s in state.out.stations}:
                state.world.stations.append(st)
                state.out.stations.append(st)
            state.world.events.append(ev)
            st_cal = next(s for s in state.out.stations if s.node_id == st.node_id)
            cands = score_event(ev, st_cal, state.world.tracks, state.params)
            state.out.scored[ev.event_id] = (ev, cands)  # so decision-only replays keep live events
            r = decide_live(state.out.scored, state.out.results, ev.event_id, state.params)
            if ev.image_crop_b64:   # keyframe: gated detection and cross-modal check (perception/vision_link.py)
                from ..perception.vision_link import load_cameras, process_keyframe
                v = process_keyframe(ev, st_cal, state.world.events, state.world.tracks,
                                     load_cameras(state.data_dir / "cameras.json"), r.icao24, state.params.c,
                                     detector=getattr(app.state, "vision_detector", None))
                if v:
                    state.vision[ev.event_id] = v
                    cm = v.get("crossmodal")
                    if isinstance(cm, dict) and not cm.get("consistent"):
                        r.notes.append("camera disagrees with the matched aircraft: " + "; ".join(cm.get("reasons", [])))
                ev.image_crop_b64 = None   # keyframes are not kept in memory or written to the database
            state.refresh_derived()
            return {"accepted": True, "event_id": ev.event_id, "status": r.status, "confidence": r.confidence,
                    "acoustic_class": r.acoustic_class, "icao24": r.icao24}

    from fastapi.staticfiles import StaticFiles

    from .routes import RouteContext, register_all
    app.mount("/static", StaticFiles(directory=STATIC), name="static")  # UI extensions live in static/ext/
    register_all(app, RouteContext(state, brain_kind, state.data_dir, lambda i: _incident(state, i), _is_image))
    return app

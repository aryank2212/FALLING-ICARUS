"""Shared state of a running dashboard: the world, the fusion output, storage, and what analysts decided."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..agent.integrity import load_or_create_key, public_b64
from ..fusion.anomaly import IncidentIds, build_incidents
from ..fusion.chaining import build_chains
from ..fusion.feedback import FeedbackLog, last_verdicts
from ..fusion.matcher import FusionParams
from ..ingest.node_protocol import NodeGateway
from ..live import LiveEngine
from ..pipeline import FusionOutput, run_fusion
from ..storage import Store
from .jobs import dump, write_atomic

DECISION_ONLY = {"null_prior", "unknown_threshold", "noise_threshold", "noise_override_posterior", "one_to_one", "temperature", "joint_weight"}


class State:
    def __init__(self, world: Any, params: FusionParams, data_dir: Path, read_only: bool = False):
        self.world = world
        self.read_only = read_only          # public demo: security.py refuses every change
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
        self.camera_worker: Any = None      # runs the detector outside the lock (live_ingest.py)
        self.camera_last: dict[str, float] = {}   # node -> time of its latest examined keyframe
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
        past = self.feedback.entries()
        for e in last_verdicts(past):
            self.status[e["anchor"]] = "confirmed" if e["verdict"] == "confirm" else "rejected"
        for e in past:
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

    def refresh_derived(self, touched: Any = None) -> None:
        """``touched``: the incident an analyst just judged, which may be older than what the engine keeps in memory."""
        self.touch()
        if self.engine is not None:   # maintained event by event; only the analyst's input can change here
            self.engine.analyst_changed(touched)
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

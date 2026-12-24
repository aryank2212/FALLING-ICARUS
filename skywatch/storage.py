"""SQLite persistence for live events, incidents, reports and analyst feedback (#45).

One file per installation, ``<data_dir>/cases.sqlite`` (WAL mode). Schema changes are numbered
migrations applied in order and recorded in ``PRAGMA user_version``, so an old database is upgraded
in place on start-up and a newer one is refused rather than silently misread.

What lives where:

* ``events`` / ``stations``: signed node events received in live mode, so a restart does not lose
  what the phones heard (scenario and session replays never write here).
* ``incidents``: the latest snapshot of every incident ever raised, with its analyst status, so the
  history survives re-runs that renumber or merge incidents.
* ``reports``: each signed agent report (JSON and Markdown), with every earlier version kept.
* ``feedback``: confirm / reject / annotate entries, append-only.
* ``decisions`` / ``chains`` / ``adsb_polls`` / ``params``: what the live engine (live.py) decided, for
  which event, with which parameters, and whether ADS-B was being received at the time.
* ``jobs``: the investigation queue (dashboard/jobs.py), so a restart resumes instead of forgetting.

The signed report JSON is stored byte-for-byte as signed; the analyst verdict stays separate.
Files under ``reports/`` and ``feedback.jsonl`` are still written (they are what people grep and
back up); on first open their contents are imported once.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

MIGRATIONS: list[tuple[str, list[str]]] = [
    ("initial schema", [
        """CREATE TABLE stations (node_id TEXT PRIMARY KEY, json TEXT NOT NULL, updated_at REAL NOT NULL)""",
        """CREATE TABLE events (event_id TEXT PRIMARY KEY, node_id TEXT NOT NULL, t_obs REAL NOT NULL,
            json TEXT NOT NULL, received_at REAL NOT NULL)""",
        """CREATE TABLE incidents (anchor TEXT PRIMARY KEY, incident_id TEXT NOT NULL, status TEXT NOT NULL,
            t_first REAL, t_last REAL, priority REAL, json TEXT NOT NULL, first_seen REAL NOT NULL, updated_at REAL NOT NULL)""",
        """CREATE TABLE reports (id INTEGER PRIMARY KEY AUTOINCREMENT, anchor TEXT NOT NULL, json TEXT NOT NULL,
            md TEXT, signed_at TEXT, created_at REAL NOT NULL)""",
        """CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, anchor TEXT NOT NULL, verdict TEXT NOT NULL,
            json TEXT NOT NULL, logged_at REAL NOT NULL)""",
        """CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)""",
    ]),
    ("indexes", [
        "CREATE INDEX idx_events_t ON events(t_obs)",
        "CREATE INDEX idx_reports_anchor ON reports(anchor, id)",
        "CREATE INDEX idx_feedback_anchor ON feedback(anchor)",
        "CREATE INDEX idx_incidents_status ON incidents(status, priority)",
    ]),
    ("live engine and job queue", [
        "ALTER TABLE events ADD COLUMN digest TEXT",      # sha256 of the signed payload: makes node retries idempotent
        "CREATE UNIQUE INDEX idx_events_digest ON events(digest) WHERE digest IS NOT NULL",
        "ALTER TABLE incidents ADD COLUMN live INTEGER NOT NULL DEFAULT 0",   # raised by the live engine, not a replay
        "CREATE INDEX idx_incidents_live ON incidents(live, t_last)",
        """CREATE TABLE decisions (event_id TEXT PRIMARY KEY, t_obs REAL NOT NULL, status TEXT NOT NULL,
            params_version INTEGER, clock_offset_s REAL NOT NULL, covered INTEGER NOT NULL, json TEXT NOT NULL,
            decided_at REAL NOT NULL)""",
        "CREATE INDEX idx_decisions_t ON decisions(t_obs)",
        """CREATE TABLE chains (chain_id TEXT PRIMARY KEY, icao24 TEXT NOT NULL, t_first REAL NOT NULL, t_last REAL NOT NULL,
            json TEXT NOT NULL)""",
        "CREATE INDEX idx_chains_t ON chains(t_last)",
        """CREATE TABLE adsb_polls (t REAL PRIMARY KEY, provider TEXT NOT NULL, ok INTEGER NOT NULL, n INTEGER NOT NULL,
            error TEXT)""",
        """CREATE TABLE params (version INTEGER PRIMARY KEY AUTOINCREMENT, json TEXT NOT NULL, created_at REAL NOT NULL)""",
        """CREATE TABLE jobs (job_id INTEGER PRIMARY KEY AUTOINCREMENT, anchor TEXT NOT NULL, incident_id TEXT NOT NULL,
            source TEXT NOT NULL, live INTEGER NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL, started_at REAL, finished_at REAL, error TEXT)""",
        "CREATE UNIQUE INDEX idx_jobs_active ON jobs(anchor) WHERE state IN ('queued', 'running')",
        "CREATE INDEX idx_jobs_started ON jobs(source, started_at)",
    ]),
]
SCHEMA_VERSION = len(MIGRATIONS)


class SchemaTooNew(RuntimeError):
    pass


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self._lock = threading.RLock()
        self.migrate()

    # ------------------------------------------------------------------ schema
    @property
    def version(self) -> int:
        return int(self.db.execute("PRAGMA user_version").fetchone()[0])

    def migrate(self) -> list[str]:
        applied = []
        with self._lock:
            v = self.version
            if v > SCHEMA_VERSION:
                raise SchemaTooNew(f"{self.path} has schema v{v}; this SKYWATCH understands up to v{SCHEMA_VERSION}")
            for n, (name, stmts) in enumerate(MIGRATIONS[v:], start=v + 1):
                self.db.execute("BEGIN")
                try:
                    for s in stmts:
                        self.db.execute(s)
                    self.db.execute(f"PRAGMA user_version = {int(n)}")
                    self.db.execute("COMMIT")
                except Exception:
                    self.db.execute("ROLLBACK")
                    raise
                applied.append(f"v{n}: {name}")
        return applied

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """One transaction. Rolls back on any error (a full disk must not leave the connection stuck in a
        half-open transaction, which would make every later write fail too). Nested use joins the outer one."""
        with self._lock:
            if self.db.in_transaction:
                yield self.db
                return
            self.db.execute("BEGIN")
            try:
                yield self.db
                self.db.execute("COMMIT")
            except BaseException:
                if self.db.in_transaction:
                    self.db.execute("ROLLBACK")
                raise

    def _all(self, sql: str, args: Iterable[Any] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return self.db.execute(sql, tuple(args)).fetchall()

    def _write(self, sql: str, args: Iterable[Any] = ()) -> None:
        with self._lock:
            self.db.execute(sql, tuple(args))

    # ------------------------------------------------------------------ events
    def add_event(self, ev: Any, st: Any, digest: str | None = None) -> None:
        """Commit an accepted event (synchronous=FULL: it survives power loss once this returns).
        A second event with an ID already in use is stored under a new ID, never dropped."""
        now = time.time()
        with self.tx() as db:
            if digest is not None:
                base, n = ev.event_id, 1
                while db.execute("SELECT 1 FROM events WHERE event_id = ?", (ev.event_id,)).fetchone():
                    n += 1
                    ev.event_id = f"{base}-{n}"
            db.execute("INSERT OR REPLACE INTO stations VALUES (?,?,?)", (st.node_id, json.dumps(st.to_dict()), now))
            db.execute("INSERT OR IGNORE INTO events (event_id, node_id, t_obs, json, received_at, digest) VALUES (?,?,?,?,?,?)",
                       (ev.event_id, ev.node_id, ev.t_obs, json.dumps(ev.to_dict()), now, digest))

    def update_event(self, ev: Any) -> None:
        self._write("UPDATE events SET json = ? WHERE event_id = ?", (json.dumps(ev.to_dict()), ev.event_id))

    def event_by_digest(self, digest: str) -> str | None:
        r = self._all("SELECT event_id FROM events WHERE digest = ?", (digest,))
        return r[0][0] if r else None

    def last_event_time(self) -> float | None:
        return self._all("SELECT MAX(t_obs) FROM events")[0][0]

    def events(self, t0: float = 0.0, t1: float = 1e12) -> list[Any]:
        from .models import AcousticEvent
        rows = self._all("SELECT json FROM events WHERE t_obs BETWEEN ? AND ? ORDER BY t_obs", (t0, t1))
        return [AcousticEvent.from_dict(json.loads(r[0])) for r in rows]

    def undecided_events(self) -> list[Any]:
        """Events accepted but not finally decided yet, e.g. because the server stopped in between."""
        from .models import AcousticEvent
        rows = self._all("SELECT json FROM events WHERE event_id NOT IN (SELECT event_id FROM decisions) ORDER BY t_obs")
        return [AcousticEvent.from_dict(json.loads(r[0])) for r in rows]

    # ------------------------------------------------------------------ live decisions, chains, coverage, parameters
    def put_decision(self, event_id: str, t_obs: float, status: str, params_version: int | None, clock_offset_s: float,
                     covered: bool, d: dict[str, Any]) -> None:
        self._write("INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?)",
                    (event_id, t_obs, status, params_version, clock_offset_s, int(covered), json.dumps(d), time.time()))

    def update_decision_notes(self, event_id: str, notes: list[str]) -> None:
        self._write("UPDATE decisions SET json = json_set(json, '$.notes', json(?)) WHERE event_id = ?", (json.dumps(notes), event_id))

    def decisions(self, t0: float = 0.0, t1: float = 1e12) -> list[tuple[dict[str, Any], float, bool]]:
        """(result, clock offset it was decided with, ADS-B covered), in time order."""
        rows = self._all("SELECT json, clock_offset_s, covered FROM decisions WHERE t_obs BETWEEN ? AND ? "
                         "ORDER BY t_obs, event_id", (t0, t1))
        return [(json.loads(j), off, bool(c)) for j, off, c in rows]

    def put_chain(self, chain_id: str, icao24: str, t_first: float, t_last: float, d: dict[str, Any]) -> None:
        self._write("INSERT OR REPLACE INTO chains VALUES (?,?,?,?,?)", (chain_id, icao24, t_first, t_last, json.dumps(d)))

    def chains(self, t0: float = 0.0, t1: float = 1e12) -> list[tuple[str, float, float, dict[str, Any]]]:
        rows = self._all("SELECT chain_id, t_first, t_last, json FROM chains WHERE t_last >= ? AND t_first <= ? ORDER BY t_first",
                         (t0, t1))
        return [(c, a, b, json.loads(j)) for c, a, b, j in rows]

    def add_poll(self, t: float, provider: str, ok: bool, n: int, error: str | None = None) -> None:
        self._write("INSERT OR REPLACE INTO adsb_polls VALUES (?,?,?,?,?)", (t, provider, int(ok), n, error))

    def polls(self, t0: float, t1: float = 1e12) -> list[tuple[float, bool, int]]:
        return [(t, bool(ok), n) for t, ok, n in
                self._all("SELECT t, ok, n FROM adsb_polls WHERE t BETWEEN ? AND ? ORDER BY t", (t0, t1))]

    def prune_polls(self, before: float) -> None:
        self._write("DELETE FROM adsb_polls WHERE t < ?", (before,))

    def add_params(self, d: dict[str, Any]) -> int:
        with self.tx() as db:
            return int(db.execute("INSERT INTO params (json, created_at) VALUES (?,?)", (json.dumps(d), time.time())).lastrowid or 0)

    def active_params(self) -> tuple[int, dict[str, Any]] | None:
        r = self._all("SELECT version, json FROM params ORDER BY version DESC LIMIT 1")
        return (r[0][0], json.loads(r[0][1])) if r else None

    def next_incident_id(self, t: float) -> str:
        """INC-YYYYMMDD-NNNN (UTC day of the first event). Numbers are never reused, across restarts too."""
        day = time.strftime("%Y%m%d", time.gmtime(t))
        with self.tx():
            n = int(self.meta(f"incident_seq:{day}") or 0) + 1
            self.set_meta(f"incident_seq:{day}", str(n))
        return f"INC-{day}-{n:04d}"

    def stations(self) -> list[Any]:
        from .models import Station
        return [Station(**json.loads(r[0])) for r in self._all("SELECT json FROM stations ORDER BY node_id")]

    # ------------------------------------------------------------------ incidents
    def upsert_incidents(self, incidents: Iterable[Any], live: bool = False) -> int:
        now, n = time.time(), 0
        with self.tx() as db:
            for i in incidents:
                d = i.to_dict()
                db.execute(
                    """INSERT INTO incidents (anchor, incident_id, status, t_first, t_last, priority, json, first_seen,
                                              updated_at, live) VALUES (?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(anchor) DO UPDATE SET incident_id=excluded.incident_id, status=excluded.status,
                         t_first=excluded.t_first, t_last=excluded.t_last, priority=excluded.priority,
                         json=excluded.json, updated_at=excluded.updated_at, live=excluded.live""",
                    (i.event_ids[0], i.incident_id, i.status, i.t_first, i.t_last, i.priority, json.dumps(d), now, now, int(live)))
                n += 1
        return n

    def live_incidents(self, t0: float = 0.0, incident_id: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT json, status FROM incidents WHERE live = 1 AND t_last >= ?"
        args: list[Any] = [t0]
        if incident_id is not None:
            q, args = q + " AND incident_id = ?", [t0, incident_id]
        return [{**json.loads(j), "status": s} for j, s in self._all(q + " ORDER BY t_first, incident_id", args)]

    # ------------------------------------------------------------------ investigation jobs
    _JOB = ("job_id", "anchor", "incident_id", "source", "live", "state", "attempts", "created_at", "started_at",
            "finished_at", "error")

    def _jobs(self, where: str, args: Iterable[Any]) -> list[dict[str, Any]]:
        # ``where`` is always one of the constant strings in this class; values are bound
        rows = self._all(f"SELECT {', '.join(self._JOB)} FROM jobs WHERE {where}", args)  # noqa: S608
        return [dict(zip(self._JOB, r)) for r in rows]

    def add_job(self, anchor: str, incident_id: str, source: str, live: bool) -> tuple[int, bool]:
        """Queue an investigation. If one is already queued or running for this incident, return that one (id, False)."""
        with self.tx() as db:
            cur = self._jobs("anchor = ? AND state IN ('queued', 'running')", (anchor,))
            if cur:
                return cur[0]["job_id"], False
            c = db.execute("INSERT INTO jobs (anchor, incident_id, source, live, state, created_at) VALUES (?,?,?,?,'queued',?)",
                           (anchor, incident_id, source, int(live), time.time()))
            return int(c.lastrowid or 0), True

    def job(self, job_id: int) -> dict[str, Any] | None:
        r = self._jobs("job_id = ?", (job_id,))
        return r[0] if r else None

    def jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._jobs("1 = 1 ORDER BY job_id DESC LIMIT ?", (limit,))

    def claim_job(self, job_id: int) -> bool:
        with self.tx() as db:
            return db.execute("UPDATE jobs SET state = 'running', started_at = ?, attempts = attempts + 1 "
                              "WHERE job_id = ? AND state = 'queued'", (time.time(), job_id)).rowcount == 1

    def finish_job(self, job_id: int, error: str | None = None) -> None:
        self._write("UPDATE jobs SET state = ?, finished_at = ?, error = ? WHERE job_id = ?",
                    ("failed" if error else "done", time.time(), error, job_id))

    def recover_jobs(self, live: bool, max_attempts: int = 3) -> list[dict[str, Any]]:
        """After a restart: jobs that were queued or running. In live mode they go back in the queue (up to
        ``max_attempts``); a replay's incidents may not exist any more, so its jobs are closed as interrupted."""
        with self.tx() as db:
            db.execute("UPDATE jobs SET state = 'failed', finished_at = ?, error = 'interrupted by a restart' "
                       "WHERE state IN ('queued', 'running') AND (live = 0 OR ? = 0 OR attempts >= ?)",
                       (time.time(), int(live), max_attempts))
            db.execute("UPDATE jobs SET state = 'queued' WHERE state = 'running'")
            return self._jobs("state = 'queued' ORDER BY job_id", ())

    def job_starts(self, source: str, since: float) -> list[float]:
        return [r[0] for r in self._all("SELECT started_at FROM jobs WHERE source = ? AND started_at >= ? ORDER BY started_at",
                                        (source, since))]

    def incidents(self, status: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        q = "SELECT json, status, first_seen, updated_at FROM incidents"
        args: tuple[Any, ...] = ()
        if status:
            q, args = q + " WHERE status = ?", (status,)
        rows = self._all(q + " ORDER BY t_first DESC LIMIT ?", (*args, int(limit)))
        return [{**json.loads(j), "status": s, "first_seen": f, "updated_at": u} for j, s, f, u in rows]

    # ------------------------------------------------------------------ reports
    def put_report(self, anchor: str, signed: dict[str, Any], md: str | None = None) -> int:
        with self._lock:
            cur = self.db.execute("INSERT INTO reports (anchor, json, md, signed_at, created_at) VALUES (?,?,?,?,?)",
                                  (anchor, json.dumps(signed, default=str), md, signed.get("signed_at"), time.time()))
            return int(cur.lastrowid or 0)

    def report(self, anchor: str) -> dict[str, Any] | None:
        r = self._all("SELECT json FROM reports WHERE anchor = ? ORDER BY id DESC LIMIT 1", (anchor,))
        return json.loads(r[0][0]) if r else None

    def report_versions(self, anchor: str) -> list[dict[str, Any]]:
        rows = self._all("SELECT id, signed_at, created_at FROM reports WHERE anchor = ? ORDER BY id", (anchor,))
        return [{"id": i, "signed_at": s, "created_at": c} for i, s, c in rows]

    # ------------------------------------------------------------------ feedback
    def add_feedback(self, entry: dict[str, Any]) -> None:
        self._write("INSERT INTO feedback (anchor, verdict, json, logged_at) VALUES (?,?,?,?)",
                    (entry.get("anchor", ""), entry.get("verdict", ""), json.dumps(entry), entry.get("logged_at", time.time())))

    def feedback(self, anchor: str | None = None) -> list[dict[str, Any]]:
        if anchor:
            rows = self._all("SELECT json FROM feedback WHERE anchor = ? ORDER BY id", (anchor,))
        else:
            rows = self._all("SELECT json FROM feedback ORDER BY id")
        return [json.loads(r[0]) for r in rows]

    # ------------------------------------------------------------------ housekeeping
    def meta(self, key: str) -> str | None:
        r = self._all("SELECT value FROM meta WHERE key = ?", (key,))
        return r[0][0] if r else None

    def set_meta(self, key: str, value: str) -> None:
        self._write("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))

    def import_legacy(self, data_dir: Path) -> dict[str, int]:
        """Import reports/*.json and feedback.jsonl written before the database existed (once)."""
        if self.meta("legacy_import"):
            return {"reports": 0, "feedback": 0}
        n_rep = n_fb = 0
        for p in sorted((Path(data_dir) / "reports").glob("*.json")):
            if p.name.endswith(".verdict.json"):
                continue
            try:
                d = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            md = p.with_suffix(".md")
            self.put_report(p.stem, d, md.read_text() if md.exists() else None)
            n_rep += 1
        fb = Path(data_dir) / "feedback.jsonl"
        if fb.exists():
            for line in fb.read_text().splitlines():
                if line.strip():
                    self.add_feedback(json.loads(line))
                    n_fb += 1
        self.set_meta("legacy_import", json.dumps({"at": time.time(), "reports": n_rep, "feedback": n_fb}))
        return {"reports": n_rep, "feedback": n_fb}

    def stats(self) -> dict[str, Any]:
        tables = ("stations", "events", "decisions", "incidents", "chains", "reports", "feedback", "jobs", "adsb_polls")
        # table names come from the fixed tuple above, never from input
        counts = {t: self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}  # noqa: S608
        return {"path": str(self.path), "schema_version": self.version, **counts}

    def close(self) -> None:
        self.db.close()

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

The signed report JSON is stored byte-for-byte as signed; the analyst verdict stays separate.
Files under ``reports/`` and ``feedback.jsonl`` are still written (they are what people grep and
back up); on first open their contents are imported once.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable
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

    def _write(self, sql: str, args: Iterable[Any] = ()) -> None:
        with self._lock:
            self.db.execute(sql, tuple(args))

    # ------------------------------------------------------------------ events
    def add_event(self, ev: Any, st: Any) -> None:
        now = time.time()
        with self._lock:
            self.db.execute("BEGIN")
            self.db.execute("INSERT OR REPLACE INTO stations VALUES (?,?,?)", (st.node_id, json.dumps(st.to_dict()), now))
            self.db.execute("INSERT OR IGNORE INTO events VALUES (?,?,?,?,?)",
                            (ev.event_id, ev.node_id, ev.t_obs, json.dumps(ev.to_dict()), now))
            self.db.execute("COMMIT")

    def events(self, t0: float = 0.0, t1: float = 1e12) -> list[Any]:
        from .models import AcousticEvent
        rows = self.db.execute("SELECT json FROM events WHERE t_obs BETWEEN ? AND ? ORDER BY t_obs", (t0, t1))
        return [AcousticEvent.from_dict(json.loads(r[0])) for r in rows]

    def stations(self) -> list[Any]:
        from .models import Station
        return [Station(**json.loads(r[0])) for r in self.db.execute("SELECT json FROM stations ORDER BY node_id")]

    # ------------------------------------------------------------------ incidents
    def upsert_incidents(self, incidents: Iterable[Any]) -> int:
        now, n = time.time(), 0
        with self._lock:
            self.db.execute("BEGIN")
            for i in incidents:
                d = i.to_dict()
                self.db.execute(
                    """INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(anchor) DO UPDATE SET incident_id=excluded.incident_id, status=excluded.status,
                         t_first=excluded.t_first, t_last=excluded.t_last, priority=excluded.priority,
                         json=excluded.json, updated_at=excluded.updated_at""",
                    (i.event_ids[0], i.incident_id, i.status, i.t_first, i.t_last, i.priority, json.dumps(d), now, now))
                n += 1
            self.db.execute("COMMIT")
        return n

    def incidents(self, status: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        q = "SELECT json, status, first_seen, updated_at FROM incidents"
        args: tuple[Any, ...] = ()
        if status:
            q, args = q + " WHERE status = ?", (status,)
        rows = self.db.execute(q + " ORDER BY t_first DESC LIMIT ?", (*args, int(limit)))
        return [{**json.loads(j), "status": s, "first_seen": f, "updated_at": u} for j, s, f, u in rows]

    # ------------------------------------------------------------------ reports
    def put_report(self, anchor: str, signed: dict[str, Any], md: str | None = None) -> int:
        with self._lock:
            cur = self.db.execute("INSERT INTO reports (anchor, json, md, signed_at, created_at) VALUES (?,?,?,?,?)",
                                  (anchor, json.dumps(signed, default=str), md, signed.get("signed_at"), time.time()))
            return int(cur.lastrowid or 0)

    def report(self, anchor: str) -> dict[str, Any] | None:
        r = self.db.execute("SELECT json FROM reports WHERE anchor = ? ORDER BY id DESC LIMIT 1", (anchor,)).fetchone()
        return json.loads(r[0]) if r else None

    def report_versions(self, anchor: str) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT id, signed_at, created_at FROM reports WHERE anchor = ? ORDER BY id", (anchor,))
        return [{"id": i, "signed_at": s, "created_at": c} for i, s, c in rows]

    # ------------------------------------------------------------------ feedback
    def add_feedback(self, entry: dict[str, Any]) -> None:
        self._write("INSERT INTO feedback (anchor, verdict, json, logged_at) VALUES (?,?,?,?)",
                    (entry.get("anchor", ""), entry.get("verdict", ""), json.dumps(entry), entry.get("logged_at", time.time())))

    def feedback(self, anchor: str | None = None) -> list[dict[str, Any]]:
        if anchor:
            rows = self.db.execute("SELECT json FROM feedback WHERE anchor = ? ORDER BY id", (anchor,))
        else:
            rows = self.db.execute("SELECT json FROM feedback ORDER BY id")
        return [json.loads(r[0]) for r in rows]

    # ------------------------------------------------------------------ housekeeping
    def meta(self, key: str) -> str | None:
        r = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return r[0] if r else None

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
        tables = ("stations", "events", "incidents", "reports", "feedback")
        # table names come from the fixed tuple above, never from input
        counts = {t: self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}  # noqa: S608
        return {"path": str(self.path), "schema_version": self.version, **counts}

    def close(self) -> None:
        self.db.close()

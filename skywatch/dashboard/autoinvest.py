"""Live-mode auto-investigation queue with a budget (#51).

In live mode a new high-priority incident should not wait for an analyst to press "Investigate":
by the time they look, the report is ready (and still needs their review). Off by default.

    SKYWATCH_AUTO_INVESTIGATE=1        enable (live mode only)
    SKYWATCH_AUTO_MIN_PRIORITY=0.6     only incidents at or above this priority
    SKYWATCH_AUTO_PER_HOUR=6           hard cap on investigations started per hour (LLM cost, API quotas)
    SKYWATCH_AUTO_PER_DAY=40           hard cap per 24 hours
    SKYWATCH_AUTO_MAX_QUEUE=20         queued incidents beyond this are dropped (and counted)

One worker thread, highest priority first. Each incident is investigated at most once, and never
if it already has a report or an analyst has closed it. Reports are signed and stored exactly as a
manual investigation would be. Per-investigation limits (tool calls, wall clock) are the agent
loop's own budget; this module budgets how many investigations run at all. Starts are counted from the
job log, so restarting the server does not reset the budget. The live engine offers an incident only once
it is closed (no further event can join), so the budget is not spent on half the evidence.
"""

from __future__ import annotations

import heapq
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AutoConfig:
    enabled: bool = False
    min_priority: float = 0.6
    per_hour: int = 6
    per_day: int = 40
    max_queue: int = 20

    @classmethod
    def from_env(cls) -> AutoConfig:
        e = os.environ

        def num(k: str, d: float) -> float:
            try:
                return float(e.get(k, d))
            except ValueError:
                return d
        return cls(e.get("SKYWATCH_AUTO_INVESTIGATE") == "1", num("SKYWATCH_AUTO_MIN_PRIORITY", 0.6),
                   int(num("SKYWATCH_AUTO_PER_HOUR", 6)), int(num("SKYWATCH_AUTO_PER_DAY", 40)),
                   int(num("SKYWATCH_AUTO_MAX_QUEUE", 20)))


@dataclass
class AutoInvestigator:
    state: Any
    brain_kind: str | None
    cfg: AutoConfig
    worker: bool = True                 # False: the caller drives step() (tests)
    seen: set[str] = field(default_factory=set)
    done: list[dict[str, Any]] = field(default_factory=list)
    dropped: int = 0
    _heap: list[tuple[float, str]] = field(default_factory=list)
    _started: deque[float] = field(default_factory=deque)   # start times over the last 24 h
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _wake: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def __post_init__(self) -> None:
        self._started.extend(self.state.store.job_starts("auto", time.time() - 86_400))

    def consider(self, incidents: list[Any], live: bool) -> list[str]:
        if not (self.cfg.enabled and live):
            return []
        added = []
        with self._lock:
            for inc in incidents:
                anchor = inc.event_ids[0]
                if anchor in self.seen or inc.status != "open" or inc.priority < self.cfg.min_priority:
                    continue
                if self.state.report_path(anchor).exists():
                    self.seen.add(anchor)
                    continue
                self.seen.add(anchor)
                if len(self._heap) >= self.cfg.max_queue:
                    self.dropped += 1
                    continue
                heapq.heappush(self._heap, (-inc.priority, anchor))
                added.append(inc.incident_id)
        if added and self.worker:
            self._ensure_worker()
            self._wake.set()
        return added

    def _ensure_worker(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, daemon=True, name="skywatch-autoinvest")
            self._thread.start()

    def _budget_wait(self) -> float:
        now = time.time()
        if self.cfg.per_hour <= 0 or self.cfg.per_day <= 0:
            return 3600.0
        while self._started and now - self._started[0] > 86_400:
            self._started.popleft()
        wait = 0.0
        for cap, span in ((self.cfg.per_hour, 3600.0), (self.cfg.per_day, 86_400.0)):
            if len(self._started) >= cap:   # free again when the cap-th most recent start leaves the span
                wait = max(wait, self._started[-cap] + span - now + 1)
        return max(0.0, wait)

    def step(self) -> dict[str, Any] | None:
        """Investigate the next queued incident if the budget allows (the worker calls this; tests too)."""
        with self._lock:
            if not self._heap or self._budget_wait() > 0:
                return None
            _, anchor = heapq.heappop(self._heap)
            self._started.append(time.time())
        return self._investigate(anchor)

    def _run(self) -> None:
        while True:
            with self._lock:
                empty, wait = not self._heap, self._budget_wait()
            if empty:
                self._wake.wait(timeout=60)
                self._wake.clear()
                continue
            if wait > 0:
                time.sleep(min(wait, 60))
                continue
            try:
                self.step()
            except Exception as e:  # keep the worker alive
                self.done.append({"error": f"{type(e).__name__}: {e}"[:300], "at": time.time()})

    def _investigate(self, anchor: str) -> dict[str, Any] | None:
        st = self.state
        with st.lock:
            inc = next((i for i in st.out.incidents if i.event_ids[0] == anchor), None)
            if inc is None or inc.status != "open" or st.report_path(anchor).exists():
                return None
            job_id, new = st.store.add_job(anchor, inc.incident_id, "auto", st.live)
        if not new:   # an analyst asked for it in the meantime
            return None
        t0 = time.time()
        d = st.jobs.run(job_id)
        if d is None:
            raise RuntimeError((st.store.job(job_id) or {}).get("error") or "investigation failed")
        rec = {"incident_id": inc.incident_id, "anchor": anchor, "classification": d.get("classification"),
               "seconds": round(time.time() - t0, 2), "at": time.time()}
        self.done.append(rec)
        return rec

    def status(self) -> dict[str, Any]:
        with self._lock:
            wait = self._budget_wait()
            return {**self.cfg.__dict__, "queued": len(self._heap), "started_last_hour": sum(t > time.time() - 3600 for t in self._started),
                    "started_last_day": len(self._started),
                    "next_slot_in_s": round(wait), "dropped": self.dropped, "recent": self.done[-20:]}

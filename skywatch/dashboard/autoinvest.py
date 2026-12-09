"""Live-mode auto-investigation queue with a budget (#51).

In live mode a new high-priority incident should not wait for an analyst to press "Investigate":
by the time they look, the report is ready (and still needs their review). Off by default.

    SKYWATCH_AUTO_INVESTIGATE=1        enable (live mode only)
    SKYWATCH_AUTO_MIN_PRIORITY=0.6     only incidents at or above this priority
    SKYWATCH_AUTO_PER_HOUR=6           hard cap on investigations started per hour (LLM cost, API quotas)
    SKYWATCH_AUTO_MAX_QUEUE=20         queued incidents beyond this are dropped (and counted)

One worker thread, highest priority first. Each incident is investigated at most once, and never
if it already has a report or an analyst has closed it. Reports are signed and stored exactly as a
manual investigation would be. Per-investigation limits (tool calls, wall clock) are the agent
loop's own budget; this module budgets how many investigations run at all.
"""

from __future__ import annotations

import heapq
import json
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
                   int(num("SKYWATCH_AUTO_PER_HOUR", 6)), int(num("SKYWATCH_AUTO_MAX_QUEUE", 20)))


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
    _started: deque[float] = field(default_factory=deque)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _wake: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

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
        if self.cfg.per_hour <= 0:
            return 3600.0
        while self._started and now - self._started[0] > 3600:
            self._started.popleft()
        return 0.0 if len(self._started) < self.cfg.per_hour else 3600 - (now - self._started[0]) + 1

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
        from ..agent.brain import make_brain
        from ..agent.integrity import sign_report
        from ..agent.investigator import investigate_incident
        st = self.state
        with st.lock:
            inc = next((i for i in st.out.incidents if i.event_ids[0] == anchor), None)
            if inc is None or inc.status != "open" or st.report_path(anchor).exists():
                return None
            out, world = st.out, st.world
        t0 = time.time()
        rep = investigate_incident(inc, out, world, brain=make_brain(self.brain_kind))
        d = sign_report(rep.to_dict(), st.signing_key)
        with st.lock:
            st.report_path(anchor).write_text(json.dumps(d, default=str))
            st.report_path(anchor, "md").write_text(rep.markdown())
            st.store.put_report(anchor, d, rep.markdown())
        rec = {"incident_id": inc.incident_id, "anchor": anchor, "classification": rep.classification,
               "seconds": round(time.time() - t0, 2), "at": time.time()}
        self.done.append(rec)
        return rec

    def status(self) -> dict[str, Any]:
        with self._lock:
            wait = self._budget_wait()
            return {**self.cfg.__dict__, "queued": len(self._heap), "started_last_hour": len(self._started),
                    "next_slot_in_s": round(wait), "dropped": self.dropped, "recent": self.done[-20:]}

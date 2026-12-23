"""Continuous ADS-B ingest for live mode: poll, fail over, keep recent tracks in memory.

`LiveTracks` appends new positions to in-memory tracks instead of rebuilding two hours of history from
SQLite after every poll. `AdsbIngester` runs the poll loop, switches to a second keyless provider when
the first keeps failing, and reports **every** poll, failed ones included, to the live engine. That poll
log is how the engine knows whether "no aircraft matched" means "no aircraft" or "we were not listening".

    ADSB_PROVIDER       first choice (adsb.lol)
    ADSB_FALLBACK       used after 3 failed polls in a row (airplanes.live, or adsb.lol if that is the
                        first choice); "none" never asks a second service
    SKYWATCH_RETENTION_DAYS   delete ADS-B positions older than this, except 10 minutes either side of
                        an incident. Unset: keep everything (roughly 100 MB a day under a busy sky)
"""

from __future__ import annotations

import bisect
import os
import threading
import time
from collections.abc import Callable, Iterable
from operator import attrgetter
from typing import Any

from .. import metrics
from ..log import get_logger
from ..models import Track, TrackPoint
from .adsb import AdsbPoller, AdsbStore

log = get_logger("adsb")
LEG_GAP_S = 600.0            # an aircraft unseen for this long starts a new track: never interpolate across the gap
FAILOVER_AFTER = 3           # failed polls in a row before switching provider
RETRY_PRIMARY_S = 600.0      # while on the fallback, try the first choice again this often
MAX_BACKOFF_S = 30.0


class LiveTracks:
    """Recent tracks, updated in place. ``tracks`` is the list the rest of the app reads."""

    def __init__(self, tracks: list[Track]):
        self.tracks = tracks
        self._current: dict[str, Track] = {t.icao24: t for t in tracks}

    def add(self, rows: Iterable[dict[str, Any]]) -> int:
        n = 0
        for r in rows:
            icao, t = r["icao24"], float(r["t"])
            tr = self._current.get(icao)
            if tr is None or (tr.points and t - tr.t_end > LEG_GAP_S):
                tr = Track(icao)
                self._current[icao] = tr
                self.tracks.append(tr)
            tr.callsign = r.get("callsign") or tr.callsign
            tr.category = r.get("category") or tr.category
            p = TrackPoint(t, r["lat"], r["lon"], r["alt_m"], r.get("gs_mps"), r.get("track_deg"), r.get("nic"), r.get("nacp"))
            if not tr.points or t > tr.t_end:
                tr.points.append(p)
                n += 1
            else:  # late or repeated position
                i = bisect.bisect_left(tr.points, t, key=attrgetter("t"))
                if tr.points[i].t != t:
                    tr.points.insert(i, p)
                    n += 1
        return n

    def trim(self, before: float) -> None:
        """Forget positions before ``before``. Point lists are replaced, never cut in place, so a
        snapshot handed to an investigation stays intact."""
        keep = []
        for tr in self.tracks:
            if not tr.points or tr.t_end < before:
                if self._current.get(tr.icao24) is tr:
                    del self._current[tr.icao24]
                continue
            if tr.t_start < before:
                tr.points = tr.points[bisect.bisect_left(tr.points, before, key=attrgetter("t")):]
            keep.append(tr)
        self.tracks[:] = keep


class AdsbIngester:
    def __init__(self, engine: Any, poller: AdsbPoller, store: AdsbStore, fallback: str | None = None,
                 clock: Callable[[], float] = time.time):
        self.engine, self.poller, self.store, self.clock = engine, poller, store, clock
        self.primary = poller.provider
        fb = fallback if fallback is not None else os.environ.get("ADSB_FALLBACK", "")
        self.fallback = fb or ("adsb.lol" if self.primary == "airplanes.live" else "airplanes.live")
        if self.fallback in ("none", self.primary):
            self.fallback = ""
        self.failures = 0
        self._primary_retry_at = 0.0
        self._pruned_at = 0.0
        self.retention_days = float(os.environ.get("SKYWATCH_RETENTION_DAYS") or 0)
        self._stop = threading.Event()

    def step(self) -> float:
        """One poll. Returns how long to wait before the next (the poller itself keeps its 5 s spacing)."""
        now = self.clock()
        probing = self.poller.provider != self.primary and now >= self._primary_retry_at
        if probing:
            self.poller.provider = self.primary
            self._primary_retry_at = now + RETRY_PRIMARY_S
        provider = self.poller.provider
        t = time.perf_counter()
        try:
            rows = self.poller.poll()
            metrics.POLL_SECONDS.observe(time.perf_counter() - t, provider=provider)
            self.store.add(rows)
        except Exception as e:  # noqa: BLE001 - any failure is a coverage gap to record, never a reason to stop polling
            self.failures += 1
            metrics.POLLS.inc(provider=provider, result="failed")
            if self.failures == 1:   # the first of a row; the rest are in the poll log and the metrics
                log.warning("poll failed", extra={"provider": provider, "error": f"{type(e).__name__}: {e}"[:200]})
            self.engine.on_poll(self.clock(), provider, None, f"{type(e).__name__}: {e}"[:200])
            if probing:
                self.poller.provider = self.fallback
                return 0.0
            if self.fallback and self.failures % FAILOVER_AFTER == 0:
                self.poller.provider = self.primary if provider == self.fallback else self.fallback
                self._primary_retry_at = self.clock() + RETRY_PRIMARY_S
                log.warning("switching provider", extra={"failed_polls": self.failures, "from": provider, "to": self.poller.provider})
            return min(MAX_BACKOFF_S, 5.0 * 2 ** min(self.failures - 1, 3))
        if self.failures:
            log.info("polls work again", extra={"provider": provider, "after_failures": self.failures})
        self.failures = 0
        metrics.POLLS.inc(provider=provider, result="ok")
        self.engine.on_poll(self.clock(), provider, rows, None)
        self._maybe_prune(now)
        return 0.0

    def _maybe_prune(self, now: float) -> None:
        if self.retention_days <= 0 or now - self._pruned_at < 86_400:
            return
        self._pruned_at = now
        keep = [(i["t_first"] - 600, i["t_last"] + 600) for i in self.engine.store.live_incidents()]
        n = self.store.prune(now - self.retention_days * 86_400, keep)
        log.info("retention: removed old positions", extra={"positions": n, "older_than_days": self.retention_days})

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                wait = self.step()
            except Exception as e:  # noqa: BLE001 - e.g. a full disk; keep trying
                metrics.ERRORS.inc(part="adsb")
                log.error("ingest: %s: %s", type(e).__name__, e)
                wait = MAX_BACKOFF_S
            self._stop.wait(wait)

    def start(self) -> None:
        threading.Thread(target=self.run, daemon=True, name="skywatch-adsb").start()

    def stop(self) -> None:
        self._stop.set()

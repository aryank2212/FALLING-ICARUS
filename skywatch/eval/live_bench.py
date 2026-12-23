"""How much does one live event cost as history grows? (`skywatch live-bench`)

Feeds synthetic hours through the live engine at the pace they would have arrived, with the ADS-B positions
arriving poll by poll, and times each accepted event and each final decision. A long-running deployment
needs both to stay flat: before the engine, every event rebuilt all chains and incidents, and the cost grew
with every hour of history.
"""

from __future__ import annotations

import heapq
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..fusion.matcher import FusionParams
from ..ingest.adsb import AdsbStore
from ..ingest.replay import Session
from ..live import LiveEngine
from ..models import Station
from ..pipeline import run_fusion
from ..sim.synthetic import Scenario, generate
from ..storage import Store


def adsb_rows(sc: Scenario) -> list[dict[str, Any]]:
    return sorted(({"icao24": t.icao24, "callsign": t.callsign, "category": t.category, "t": p.t, "lat": p.lat, "lon": p.lon,
                    "alt_m": p.alt_m, "gs_mps": p.gs_mps, "track_deg": p.track_deg, "nic": p.nic, "nacp": p.nacp}
                   for t in sc.tracks for p in t.points), key=lambda r: r["t"])


def new_engine(stations: list[Station], path: Path, params: FusionParams | None = None, **kw: Any) -> LiveEngine:
    world = Session([Station(**s.to_dict()) for s in stations], [], [], {}, "live")
    out = run_fusion(world.stations, [], [], params)
    return LiveEngine(world, out, Store(path), threading.RLock(), out.params, **kw)


def replay(engine: LiveEngine, sc: Scenario, poll_s: float = 10.0, outages: list[tuple[float, float]] | None = None,
           delay_s: float = 5.0) -> dict[str, list[float]]:
    """Run a scenario through the engine on a simulated clock. Returns per-call timings in ms."""
    st = {s.node_id: s for s in sc.stations}
    t0 = min(t.t_start for t in sc.tracks) - 200
    t1 = max([e.t_obs for e in sc.events] + [t.t_end for t in sc.tracks]) + engine.settle_s + 60
    steps: list[tuple[float, int, Any]] = [(e.t_obs + delay_s, i, e) for i, e in enumerate(sc.events)]
    heapq.heapify(steps)
    rows, k = adsb_rows(sc), 0
    took: dict[str, list[float]] = {"ingest": [], "tick": []}
    now = t0
    while now <= t1:
        a = k
        while k < len(rows) and rows[k]["t"] <= now:
            k += 1
        if any(x <= now <= y for x, y in outages or []):
            engine.on_poll(now, "sim", None, "simulated outage")
        else:
            engine.on_poll(now, "sim", rows[a:k], None)
        while steps and steps[0][0] <= now:
            ev = heapq.heappop(steps)[2]
            t = time.perf_counter()
            engine.ingest(ev, st[ev.node_id])
            took["ingest"].append((time.perf_counter() - t) * 1000)
        n = len(engine.pending)
        t = time.perf_counter()
        while engine.tick(now):
            pass
        if len(engine.pending) < n:
            took["tick"].append((time.perf_counter() - t) * 1000 / (n - len(engine.pending)))
        now += poll_s
    return took


def bench(hours: int = 24, seed: int = 11) -> dict[str, Any]:
    sc = generate(seed=seed, n_adsb=45 * hours, n_drones=6 * hours, n_dark_heli=2 * hours, n_noise=40 * hours, duration_s=3600.0 * hours)
    with tempfile.TemporaryDirectory() as d:
        e = new_engine(sc.stations, Path(d) / "c.sqlite")
        e.attach_adsb(AdsbStore(), now=sc.t0)   # as in a real deployment: old positions leave memory
        took = replay(e, sc)
        e.store.close()

    def stats(xs: list[float]) -> dict[str, float]:
        xs = sorted(xs)
        return {"median_ms": round(xs[len(xs) // 2], 1), "p95_ms": round(xs[int(0.95 * (len(xs) - 1))], 1)}
    n = max(1, len(took["ingest"]) // 6)
    return {"hours": hours, "events": len(took["ingest"]),
            "on_arrival": {"first_sixth": stats(took["ingest"][:n]), "last_sixth": stats(took["ingest"][-n:])},
            "final_decision": {"first_sixth": stats(took["tick"][:n]), "last_sixth": stats(took["tick"][-n:])}}

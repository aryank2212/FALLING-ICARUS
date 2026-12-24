"""`GET /api/nodes/health`: which sensor nodes are working, quiet or probably down (skywatch/node_health.py)."""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Any

from ...node_health import node_health
from . import RouteContext

CACHE_S = 20.0   # each answer walks every track in memory, and every open dashboard asks


def register(app: Any, ctx: RouteContext) -> None:
    st = ctx.state
    cache: dict[str, Any] = {"at": -1e9, "key": None, "value": None}
    busy = threading.Lock()

    @app.get("/api/nodes/health")
    def nodes_health() -> dict[str, Any]:
        with busy:
            key = st.revision if st.engine is None else None   # a recorded session changes only when it is re-run
            if cache["value"] is not None and cache["key"] == key and (key is not None or time.monotonic() - cache["at"] < CACHE_S):
                return cache["value"]
            with st.lock:
                live = st.engine is not None and st.engine.adsb_store is not None
                events = list(st.world.events)
                now = time.time() if live else max((e.t_obs for e in events), default=time.time())
                stations = [dataclasses.replace(s) for s in st.out.stations]
                tracks = [dataclasses.replace(t, points=list(t.points)) for t in st.world.tracks]
                status_of = {r.event_id: r.status for r in st.out.results}
                p = st.params
            nodes = node_health(stations, tracks, events, status_of, p, now)
            cache.update(at=time.monotonic(), key=key, value={"now": now, "live": live, "nodes": [n.to_dict() for n in nodes]})
            return cache["value"]

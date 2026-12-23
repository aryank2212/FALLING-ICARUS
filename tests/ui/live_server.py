"""Live-mode dashboard for the browser test (tests/ui/live.mjs): no network, controllable feed.

    python tests/ui/live_server.py [port]

Decisions settle after 3 s instead of 135. ``POST /test/feed?up=0|1`` switches the simulated ADS-B feed, and
``POST /test/break?n=2`` makes the next n node events fail with 503, as a full disk would.
"""

import os
import sys
import tempfile
import threading
import time

os.environ.update(SKYWATCH_NODE_KEYS="phone-1:k", SKYWATCH_OFFLINE="1", SKYWATCH_SETTLE_S="3")

import sqlite3  # noqa: E402

import uvicorn  # noqa: E402

from skywatch.dashboard.app import create_app  # noqa: E402
from skywatch.ingest.adsb import AdsbStore  # noqa: E402
from skywatch.ingest.replay import Session  # noqa: E402
from skywatch.models import Station  # noqa: E402

app = create_app(Session([Station("home", 52.05, 5.15)], [], [], {}, "live"), data_dir=tempfile.mkdtemp(), brain_kind="scripted")
sky = app.state.sky
feed, broken = {"up": True}, {"n": 0}
real_add = sky.store.add_event


def add_event(*a, **k):
    if broken["n"] > 0:
        broken["n"] -= 1
        raise sqlite3.OperationalError("simulated full disk")
    return real_add(*a, **k)


sky.store.add_event = add_event


@app.post("/test/feed")
def set_feed(up: int) -> dict:
    feed["up"] = bool(up)
    if not up:   # pretend the last good answer is long ago
        sky.engine.poll_ok.clear()
    return feed


@app.post("/test/break")
def set_break(n: int) -> dict:
    broken["n"] = n
    return broken


def poll() -> None:
    while True:
        t = time.time()
        row = {"icao24": "abc123", "t": t, "lat": 52.3 + (t % 600) / 6000, "lon": 5.5, "alt_m": 9000.0, "category": "A3"}
        sky.engine.on_poll(t, "sim", [row] if feed["up"] else None, None if feed["up"] else "simulated outage")
        time.sleep(1)


sky.engine.attach_adsb(AdsbStore())
for ago in (90, 60, 30):
    sky.engine.on_poll(time.time() - ago, "sim", [], None)
threading.Thread(target=poll, daemon=True).start()
sky.engine.start(sky.live_tick)
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8918, log_level="warning")

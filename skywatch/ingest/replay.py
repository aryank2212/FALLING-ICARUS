"""Replay: load a recorded session or a synthetic scenario as a World.

A session directory holds:
  stations.json   [{"node_id", "lat", "lon", "alt_m", "has_bearing"}]
  adsb.jsonl      normalised ADS-B rows (from `skywatch record-adsb`)
  events.jsonl    AcousticEvent rows (from `skywatch extract-audio` or the live node gateway)
  context.json    optional offline context (weather / osm / registry) for the agent
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..models import AcousticEvent, Station, Track
from .adsb import load_jsonl


@dataclass
class Session:
    stations: list[Station]
    tracks: list[Track]
    events: list[AcousticEvent]
    context: dict[str, Any] = field(default_factory=dict)
    name: str = "session"


def load_session(path: str | Path) -> Session:
    p = Path(path)
    if p.is_file() and p.suffix == ".json":  # synthetic scenario
        from ..sim.synthetic import Scenario
        sc = Scenario.load(p)
        return Session(sc.stations, sc.tracks, sc.events, sc.context, p.stem)
    stations = [Station(**s) for s in json.loads((p / "stations.json").read_text())]
    tracks = load_jsonl(p / "adsb.jsonl") if (p / "adsb.jsonl").exists() else []
    events = []
    if (p / "events.jsonl").exists():
        events = [AcousticEvent.from_dict(json.loads(line)) for line in (p / "events.jsonl").read_text().splitlines() if line.strip()]
    ctx = json.loads((p / "context.json").read_text()) if (p / "context.json").exists() else {}
    return Session(stations, tracks, sorted(events, key=lambda e: e.t_obs), ctx, p.name)


def save_events(events: list[AcousticEvent], path: str | Path) -> None:
    with open(path, "a") as f:
        for e in events:
            f.write(json.dumps(e.to_dict()) + "\n")

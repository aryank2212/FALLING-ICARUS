"""Real-data sessions: manifest, validation, labelling helpers and a dataset card (#17, #18).

A session directory (see ingest/replay.py) gains an optional ``session.json`` manifest:

    {"name": "utrecht-2026-12-09", "recorded_by": "...", "license": "CC-BY-4.0",
     "consent": "recorded on my own property; no conversations captured", "location_precision_km": 1,
     "hardware": "Pixel 8 phone node + ESP32/INMP441", "notes": "..."}

``validate`` checks a session before it is shared or evaluated (files present and parseable, events
inside the ADS-B time range, truth labels well-formed, station positions sensible, no raw audio or
images inside). ``card`` writes DATASET.md: what is in it, how it was labelled, label counts, ADS-B
coverage, and the privacy notes a reader needs. Station coordinates in the card are rounded to the
manifest's ``location_precision_km`` (default 1 km): a node usually sits at someone's home.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .ingest.replay import load_session

TRUTH = re.compile(r"^(adsb:[0-9a-f]{6}(:[a-z]+)?|unknown:[a-z]+(:[\w-]+)?|noise:[a-z]+)$")
FORBIDDEN_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".jpg", ".jpeg", ".png", ".webp", ".mp4"}


def manifest(path: str | Path) -> dict[str, Any]:
    p = Path(path) / "session.json"
    return json.loads(p.read_text()) if p.exists() else {}


def validate(path: str | Path) -> dict[str, Any]:
    root = Path(path)
    errors: list[str] = []
    warnings: list[str] = []
    for f in ("stations.json", "events.jsonl"):
        if not (root / f).exists():
            errors.append(f"missing {f}")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}
    try:
        s = load_session(root)
    except Exception as e:  # report, do not crash
        return {"ok": False, "errors": [f"cannot load: {type(e).__name__}: {e}"], "warnings": warnings}
    for st in s.stations:
        if not (-90 <= st.lat <= 90 and -180 <= st.lon <= 180) or (st.lat == 0 and st.lon == 0):
            errors.append(f"station {st.node_id} has an implausible position")
    nodes = {st.node_id for st in s.stations}
    bad_node = {e.node_id for e in s.events} - nodes
    if bad_node:
        errors.append(f"events from nodes not in stations.json: {sorted(bad_node)}")
    bad_truth = [e.event_id for e in s.events if e.truth and not TRUTH.match(e.truth)]
    if bad_truth:
        errors.append(f"{len(bad_truth)} malformed truth labels, e.g. {bad_truth[:3]}")
    if not s.tracks:
        warnings.append("no adsb.jsonl: events cannot be matched or evaluated")
    elif s.events:
        t0 = min(p.t for tr in s.tracks for p in tr.points)
        t1 = max(p.t for tr in s.tracks for p in tr.points)
        outside = [e.event_id for e in s.events if not t0 - 60 <= e.t_obs <= t1 + 60]
        if outside:
            warnings.append(f"{len(outside)} events outside the ADS-B time range (clock problem?)")
        icaos = {tr.icao24 for tr in s.tracks}
        dangling = [e.event_id for e in s.events if e.truth and e.truth.startswith("adsb:") and e.truth.split(":")[1] not in icaos]
        if dangling:
            errors.append(f"{len(dangling)} labels name an aircraft that is not in adsb.jsonl")
    leaked = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.suffix.lower() in FORBIDDEN_SUFFIXES)
    if leaked:
        errors.append(f"raw audio/images must not be in a shared session: {leaked[:5]}")
    if any(e.image_crop_b64 for e in s.events):
        errors.append("events carry image crops; strip them before sharing")
    m = manifest(root)
    for k in ("license", "consent"):
        if not m.get(k):
            warnings.append(f"session.json has no '{k}'")
    labelled = sum(1 for e in s.events if e.truth)
    return {"ok": not errors, "errors": errors, "warnings": warnings, "events": len(s.events), "labelled": labelled,
            "nodes": len(s.stations), "adsb_tracks": len(s.tracks)}


def suggestions(path: str | Path, top: int = 3) -> list[dict[str, Any]]:
    """Per event: the fusion's ranked candidates, to make hand-labelling fast (the human decides)."""
    from .pipeline import run_fusion
    s = load_session(path)
    out = run_fusion(s.stations, s.tracks, s.events, weather=(s.context or {}).get("weather"))
    res = {r.event_id: r for r in out.results}
    rows = []
    for e in s.events:
        r = res.get(e.event_id)
        rows.append({"event_id": e.event_id, "node_id": e.node_id, "t_obs": e.t_obs, "class": e.top_class,
                     "snr_db": e.snr_db, "truth": e.truth, "status": r.status if r else None,
                     "p_unknown": r.p_unknown if r else None,
                     "candidates": [{"icao24": c.icao24, "callsign": c.callsign, "posterior": c.posterior, "dt_s": c.dt_s,
                                     "range_km": round(c.cpa_range_m / 1000, 1)} for c in (r.candidates[:top] if r else [])]})
    return rows


def write_labels(path: str | Path, labels: dict[str, str]) -> int:
    """Set truth labels in events.jsonl (validated); returns how many changed."""
    p = Path(path) / "events.jsonl"
    lines = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    n = 0
    for d in lines:
        lab = labels.get(d["event_id"])
        if lab is not None:
            if lab and not TRUTH.match(lab):
                raise ValueError(f"bad label for {d['event_id']}: {lab!r}")
            if d.get("truth") != (lab or None):
                d["truth"] = lab or None
                n += 1
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(d) + "\n" for d in lines))
    tmp.replace(p)
    return n


def _round(v: float, km: float) -> float:
    step = km / 111.0
    return round(round(v / step) * step, 3)


def card(path: str | Path) -> str:
    root = Path(path)
    s = load_session(root)
    m = manifest(root)
    v = validate(root)
    km = float(m.get("location_precision_km", 1.0))
    def label_kind(truth: str | None) -> str:
        if not truth:
            return "unlabelled"
        parts = truth.split(":")
        if parts[0] == "adsb":
            return "adsb" + (f":{parts[2]}" if len(parts) > 2 else "")
        return ":".join(parts[:2])
    labels = Counter(label_kind(e.truth) for e in s.events)
    t = [e.t_obs for e in s.events]
    hours = (max(t) - min(t)) / 3600 if t else 0.0
    import datetime as dt
    span = (f"{dt.datetime.fromtimestamp(min(t), dt.UTC):%Y-%m-%d %H:%M} to {dt.datetime.fromtimestamp(max(t), dt.UTC):%Y-%m-%d %H:%M} UTC"
            if t else "no events")
    L = [f"# Dataset card: {m.get('name', root.name)}", "",
         "Acoustic events from SKYWATCH sensor nodes with time-aligned ADS-B, for matching and triage research.",
         "Events are summaries (time, SNR, duration, class probabilities or band levels). **No raw audio.**", "",
         "## Contents", "",
         "| | |", "|---|---|",
         f"| Time span | {span} ({hours:.1f} h) |",
         f"| Nodes | {len(s.stations)} |",
         f"| Acoustic events | {len(s.events)} ({v.get('labelled', 0)} labelled) |",
         f"| ADS-B tracks | {len(s.tracks)} |",
         f"| Recorded by | {m.get('recorded_by', 'not stated')} |",
         f"| Hardware | {m.get('hardware', 'not stated')} |",
         f"| License | {m.get('license', 'NOT STATED: do not redistribute until set')} |", "",
         "## Nodes (positions rounded)", "",
         f"Rounded to about {km:g} km: a node usually sits at someone's home.", "",
         "| node | lat | lon | bearing |", "|---|---|---|---|"]
    L += [f"| {st.node_id} | {_round(st.lat, km)} | {_round(st.lon, km)} | {'yes' if st.has_bearing else 'no'} |" for st in s.stations]
    L += ["", "## Labels", "", "Format: `adsb:<icao24>[:<class>]`, `unknown:<class>`, `noise:<kind>`. Labelled by a human against",
          "the ADS-B log, using `skywatch label` suggestions as a starting point.", "", "| label | events |", "|---|---|"]
    L += [f"| {k} | {n} |" for k, n in sorted(labels.items(), key=lambda kv: -kv[1])]
    L += ["", "## Consent and privacy", "", m.get("consent") or "**Not stated.** Say where and how this was recorded before sharing.",
          "", "- Only summaries leave the node; no conversations can be reconstructed from this data.",
          "- ADS-B is public broadcast data; aircraft are identified by transponder address, not by person.",
          "- Do not use this data to locate or track individuals.", "",
          "## Validation", "", "OK" if v["ok"] else "**Problems:** " + "; ".join(v["errors"])]
    if v["warnings"]:
        L += ["", "Warnings: " + "; ".join(v["warnings"])]
    if m.get("notes"):
        L += ["", "## Notes", "", str(m["notes"])]
    return "\n".join(L) + "\n"


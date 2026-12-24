"""End-to-end check on rendered audio: scenario -> WAV -> extract-audio -> fusion -> metrics.

    python -m skywatch.eval.audio_e2e                      # held-out test seeds 101-103
    python -m skywatch.eval.audio_e2e --seeds 101 --keep out/   # keep the WAVs and session dirs

For each seed this renders every station's recording (`sim/audio.py`), runs the same
event extractor and classifier `skywatch extract-audio` uses, labels the extracted events
against the rendered ground truth, writes a replay session (stations.json, adsb.jsonl,
events.jsonl) and scores it with the same fusion and metrics as `skywatch eval-real`.
It prints those numbers beside the feature-level numbers for the same seeds.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from ..ingest.audio_events import extract_events, read_wav
from ..ingest.replay import load_session, save_events
from ..models import AcousticEvent
from ..pipeline import run_fusion
from ..sim.audio import detection_summary, label_events, render
from ..sim.synthetic import Scenario, generate
from .benchmark import shipped_params
from .metrics import evaluate, merge

DEFAULT_SEEDS = [101, 102, 103]


def write_session(sc: Scenario, events: list[AcousticEvent], d: Path) -> None:
    """A replay session directory, as a field deployment would produce it."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "stations.json").write_text(json.dumps([s.to_dict() for s in sc.stations]))
    with open(d / "adsb.jsonl", "w") as f:
        for tr in sc.tracks:
            for p in tr.points:
                f.write(json.dumps({"icao24": tr.icao24, "t": p.t, "lat": p.lat, "lon": p.lon, "alt_m": p.alt_m,
                                    "gs_mps": p.gs_mps, "track_deg": p.track_deg, "callsign": tr.callsign,
                                    "category": tr.category, "nic": p.nic, "nacp": p.nacp}) + "\n")
    ev = d / "events.jsonl"
    ev.unlink(missing_ok=True)
    save_events(events, ev)
    (d / "context.json").write_text(json.dumps(sc.context))


def run_seed(seed: int, work: Path, params: Any, backend: str = "yamnet") -> dict[str, Any]:
    sc = generate(seed=seed)
    t = time.perf_counter()
    rendered = render(sc, work / f"seed{seed}" / "wav")
    t_render = time.perf_counter() - t
    events: list[AcousticEvent] = []
    detection: list[dict[str, dict[str, int]]] = []
    for sa in rendered:
        x, sr = read_wav(sa.wav)
        evs = extract_events(x, sr, sa.station.node_id, sa.t0_local, backend=backend)
        label_events(evs, sa)
        detection.append(detection_summary(sa, evs))
        events += evs
    session = work / f"seed{seed}" / "session"
    write_session(sc, events, session)
    w = load_session(session)          # round-trip through the on-disk format, as eval-real does
    out = run_fusion(w.stations, w.tracks, w.events, params, weather=w.context.get("weather"))
    audio = evaluate([e for e in w.events if e.truth], out.results)
    feat_out = run_fusion(sc.stations, sc.tracks, sc.events, params, weather=sc.context.get("weather"))
    feature = evaluate(sc.events, feat_out.results)
    calib = {n: {"est": round(c.clock_offset_s, 2), "true": sc.true_clock_offsets[n]} for n, c in out.calibration.items()}
    return {"seed": seed, "audio": audio, "feature": feature, "detection": detection, "calibration": calib,
            "render_s": round(t_render, 1)}


def pool_detection(rows: list[dict[str, dict[str, int]]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        for k, v in r.items():
            acc = out.setdefault(k, {})
            for kk, vv in v.items():
                acc[kk] = acc.get(kk, 0) + vv
    return out


AIRCRAFT = ("jet", "prop", "helicopter", "drone")


def summarize(det: dict[str, dict[str, int]], a: dict[str, Any]) -> dict[str, Any]:
    """The headline numbers of an audio run, flat, for a regression gate to compare."""
    dom = sum(det.get(k, {}).get("dominant", 0) for k in AIRCRAFT)
    aud = sum(det.get(k, {}).get("audible", 0) for k in AIRCRAFT)
    ev = det.get("_events", {})
    return {
        "dominant_aircraft_recall": round(sum(det.get(k, {}).get("dominant_detected", 0) for k in AIRCRAFT) / dom, 4) if dom else 0.0,
        "audible_aircraft_recall": round(sum(det.get(k, {}).get("detected", 0) for k in AIRCRAFT) / aud, 4) if aud else 0.0,
        "events": ev.get("total", 0), "duplicate_events": ev.get("duplicates", 0), "background_events": ev.get("background", 0),
        "track_f1": a["track_matching"]["f1"], "unknown_f1": a["unknown_flag"]["f1"],
        "noise_false_alarm_rate": a["false_alarm_rate_noise"],
        "fused_class_accuracy": a["class_fused"]["_accuracy"]["value"],
    }


def report(runs: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    a, f = merge([r["audio"] for r in runs]), merge([r["feature"] for r in runs])
    det = pool_detection([d for r in runs for d in r["detection"]])
    lines = [f"seeds {[r['seed'] for r in runs]}", "",
             "Detection per station pass (audible: peak >= 4 dB over the background; dominant: >= 6 dB over",
             "everything else heard at that moment):", "",
             "| source | audible | detected | dominant | dominant detected |", "|---|---|---|---|---|"]
    for k in ("jet", "prop", "helicopter", "drone", "noise"):
        if k in det:
            v = det[k]
            lines.append(f"| {k} | {v['audible']} | {v['detected']} | {v['dominant']} | {v['dominant_detected']} |")
    ev = det.get("_events", {})
    lines += ["", f"Extracted events: {ev.get('total', 0)}, of which {ev.get('duplicates', 0)} repeat a source "
              f"and {ev.get('background', 0)} have no source above the floor.", "",
              "| metric | feature-level sim | rendered audio |", "|---|---|---|"]
    for name, get in [
        ("scored events", lambda m: m["n_events"]),
        ("track matching P / R / F1", lambda m: f"{m['track_matching']['precision']:.3f} / {m['track_matching']['recall']:.3f} / {m['track_matching']['f1']:.3f}"),
        ("unknown flag P / R / F1", lambda m: f"{m['unknown_flag']['precision']:.3f} / {m['unknown_flag']['recall']:.3f} / {m['unknown_flag']['f1']:.3f}"),
        ("hidden objects flagged", lambda m: f"{m['hidden_objects']['flagged']}/{m['hidden_objects']['heard']}"),
        ("noise false-alarm rate", lambda m: f"{m['false_alarm_rate_noise']:.3f}"),
        ("ADS-B flagged unknown", lambda m: f"{m['adsb_flagged_unknown_rate']:.3f}"),
        ("acoustic class accuracy", lambda m: f"{m['class_acoustic']['_accuracy']['value']:.3f} (n={m['class_acoustic']['_accuracy']['n']})"),
        ("fused class accuracy", lambda m: f"{m['class_fused']['_accuracy']['value']:.3f}"),
    ]:
        lines.append(f"| {name} | {get(f)} | {get(a)} |")
    lines += ["", "outcomes, feature: " + json.dumps(f["counts"]), "outcomes, audio: " + json.dumps(a["counts"])]
    for r in runs:
        lines.append(f"seed {r['seed']}: clock offsets est/true {json.dumps(r['calibration'])}")
    return "\n".join(lines), {"seeds": [r["seed"] for r in runs], "summary": summarize(det, a), "audio": a, "feature": f, "detection": det,
                              "runs": [{k: v for k, v in r.items() if k not in ("audio", "feature")} for r in runs]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--keep", help="directory to keep WAVs and sessions in (default: a temp dir, deleted)")
    ap.add_argument("--backend", default="yamnet", choices=["yamnet", "bands", "probe", "panns", "auto"],
                    help="classifier: yamnet (default, what extract-audio uses) | bands (what a band-level node gets) | ...")
    ap.add_argument("--out-json")
    a = ap.parse_args(argv)
    params, best, _ = shipped_params()
    seeds = [int(s) for s in a.seeds.split(",")]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(a.keep) if a.keep else Path(tmp)
        runs = []
        for s in seeds:
            t = time.perf_counter()
            runs.append(run_seed(s, work, params, a.backend))
            print(f"seed {s}: {time.perf_counter() - t:.0f}s", flush=True)
    text, data = report(runs)
    print(f"thresholds {best}\n{text}")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(data, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""`skywatch label` and `skywatch dataset`: label a recorded session, validate it, write its card."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

HELP = ("label: a<N> = the N-th suggested aircraft, adsb:<icao24>, u:<class> (no ADS-B), n:<kind> (noise),"
        " Enter = keep, s = skip the rest")


def cmd_label(a: argparse.Namespace) -> int:
    from ..datasets import TRUTH, suggestions, write_labels
    rows = suggestions(a.session)
    todo = [r for r in rows if a.all or not r["truth"]]
    if a.suggest:
        print(json.dumps(todo, indent=1))
        return 0
    print(f"{len(todo)} events to label. {HELP}")
    labels: dict[str, str] = {}
    for r in todo:
        when = dt.datetime.fromtimestamp(r["t_obs"], dt.UTC).strftime("%H:%M:%S")
        print(f"\n{r['event_id']} {when} UTC at {r['node_id']}: class {r['class']}, SNR {r['snr_db']} dB, "
              f"fusion says {r['status']} (p_unknown {r['p_unknown']}); current label {r['truth']}")
        for i, c in enumerate(r["candidates"], 1):
            print(f"   a{i}: {c['icao24']} {c['callsign'] or ''} posterior {c['posterior']} dt {c['dt_s']} s range {c['range_km']} km")
        while True:
            ans = input("label> ").strip()
            if ans in ("", "s"):
                break
            if ans.startswith("a") and ans[1:].isdigit() and 1 <= int(ans[1:]) <= len(r["candidates"]):
                ans = "adsb:" + r["candidates"][int(ans[1:]) - 1]["icao24"]
            elif ans.startswith("u:"):
                ans = "unknown:" + ans[2:]
            elif ans.startswith("n:"):
                ans = "noise:" + ans[2:]
            if TRUTH.match(ans):
                labels[r["event_id"]] = ans
                break
            print("  not a valid label. " + HELP)
        if ans == "s":
            break
    n = write_labels(a.session, labels)
    print(f"saved {n} label(s) to {Path(a.session) / 'events.jsonl'}")
    return 0


def cmd_dataset(a: argparse.Namespace) -> int:
    from ..datasets import card, validate
    v = validate(a.session)
    if a.action == "validate":
        print(json.dumps(v, indent=2))
        return 0 if v["ok"] else 1
    out = Path(a.out or Path(a.session) / "DATASET.md")
    out.write_text(card(a.session))
    print(f"wrote {out}" + ("" if v["ok"] else f" (validation problems: {'; '.join(v['errors'])})"))
    return 0 if v["ok"] else 1


def register(sub) -> None:
    p = sub.add_parser("label", help="label a recorded session's events with fusion suggestions (interactive)")
    p.add_argument("--session", required=True)
    p.add_argument("--all", action="store_true", help="also revisit events that already have a label")
    p.add_argument("--suggest", action="store_true", help="print suggestions as JSON instead of prompting")
    p.set_defaults(fn=cmd_label)
    p = sub.add_parser("dataset", help="validate a session or write its dataset card (DATASET.md)")
    p.add_argument("action", choices=["validate", "card"])
    p.add_argument("--session", required=True)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_dataset)

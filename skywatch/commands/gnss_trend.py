"""`skywatch gnss-trend`: GNSS interference time series (CSV or JSON)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..cli import _world
    from ..fusion.gnss_timeseries import episodes, interference_timeseries, to_csv, to_json
    bins = interference_timeseries(_world(a).tracks, bin_s=a.bin)
    if a.out:
        Path(a.out).write_text(json.dumps(to_json(bins)) if a.out.endswith(".json") else to_csv(bins))
        print(f"wrote {a.out}: {len(bins)} bins")
    for e in episodes(bins):
        f = lambda t: dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%d %H:%M")  # noqa: E731
        print(f"episode {f(e['t_start'])} .. {f(e['t_end'])} UTC: up to {e['peak_degraded']} aircraft "
              f"({e['peak_fraction']:.0%}) degraded")
    return 0


def register(sub) -> None:
    p = sub.add_parser("gnss-trend", help="GNSS interference time series and episodes (CSV/JSON)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--scenario")
    src.add_argument("--session")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--bin", type=float, default=300.0, help="bin size in seconds")
    p.add_argument("--out", help="write .csv or .json")
    p.set_defaults(fn=run)

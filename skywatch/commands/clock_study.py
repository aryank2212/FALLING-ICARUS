"""`skywatch clock-study`: persistent (Bayesian) clock calibration vs. per-session, on synthetic days."""

from __future__ import annotations

import argparse


def run(a: argparse.Namespace) -> int:
    from ..eval.clock_study import study
    r = study(days=a.days, minutes=a.minutes)
    print(f"{r['days']} sessions of {r['minutes_per_session']:g} min, same nodes, slowly drifting clocks")
    print(" day  fresh MAE s  with prior MAE s")
    for x in r["rows"]:
        print(f"{x['day']:>4}  {x['fresh_mae_s']:>11.3f}  {x['prior_mae_s']:>16.3f}")
    print(f"mean  {r['fresh_mae_s']:>11.3f}  {r['prior_mae_s']:>16.3f}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("clock-study", help="persistent clock calibration vs. per-session (synthetic)")
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--minutes", type=float, default=30)
    p.set_defaults(fn=run)

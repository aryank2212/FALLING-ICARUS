"""`skywatch tdoa-demo`: localise drones with a GPS-timed micro-mesh (synthetic) and score the fixes."""

from __future__ import annotations

import argparse


def run(a: argparse.Namespace) -> int:
    from ..pipeline import run_fusion
    from ..sim.mesh import generate_mesh, score
    tot = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        ms = generate_mesh(seed=seed, ring_m=a.ring, onset_sigma_s=a.sigma_ms / 1000)
        sc = ms.scenario
        out = run_fusion(sc.stations, sc.tracks, sc.events, weather=sc.context["weather"], calibrate=False)
        s = score(ms, out.tdoa_fixes)
        tot.append(s)
        print(f"seed {seed}: {s['fixes']} fixes from {s['groups_with_3plus_nodes']} onset groups heard at >=3 nodes; "
              f"median error {s['median_error_m']} m, p90 {s['p90_error_m']} m, truth inside 95% ellipse {s['inside_95pct_ellipse']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("tdoa-demo", help="TDOA localisation on a synthetic GPS-timed micro-mesh, scored")
    p.add_argument("--seeds", default="7,11,13")
    p.add_argument("--ring", type=float, default=250.0, help="mesh node spacing from the centre node, m")
    p.add_argument("--sigma-ms", type=float, default=1.0, help="onset timing noise (GPS-PPS ~1 ms, NTP ~10-20 ms)")
    p.set_defaults(fn=run)

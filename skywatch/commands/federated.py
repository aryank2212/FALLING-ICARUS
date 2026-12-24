"""`skywatch federated-demo`: federated probe training, FedAvg vs. trimmed mean, with poisoned nodes."""

from __future__ import annotations

import argparse
import json


def run(a: argparse.Namespace) -> int:
    from ..perception.federated import simulate
    r = simulate(n_clients=a.clients, attackers=a.attackers, attack=a.attack, rounds=a.rounds, seed=a.seed)
    print(json.dumps(r, indent=1))
    print("synthetic stand-in clips: compare the two aggregators, do not read the absolute accuracy as real")
    return 0


def register(sub) -> None:
    p = sub.add_parser("federated-demo", help="federated learning prototype: FedAvg vs trimmed mean under poisoning")
    p.add_argument("--clients", type=int, default=7)
    p.add_argument("--attackers", type=int, default=1)
    p.add_argument("--attack", choices=["scale", "flip"], default="scale")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run)

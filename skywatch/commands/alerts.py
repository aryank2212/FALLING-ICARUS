"""`skywatch alerts test`: send a test message to every configured alert channel."""

from __future__ import annotations

import argparse
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..alerts import AlertConfig, Alerter
    al = Alerter(AlertConfig.from_env(), Path(a.data_dir) / "alerts.jsonl")
    if not al.enabled:
        print("no alert channel configured; set SKYWATCH_ALERT_NTFY, _SLACK, _DISCORD or _WEBHOOK")
        return 2
    r = al.send_test()
    for ch, why in r["channels"].items():
        print(f"{ch}: {why}")
    return 0 if all(w.startswith("HTTP 2") for w in r["channels"].values()) else 1


def register(sub) -> None:
    from ..config import data_dir
    p = sub.add_parser("alerts", help="send a test message to the configured alert channels")
    p.add_argument("action", choices=["test"])
    p.add_argument("--data-dir", default=data_dir())
    p.set_defaults(fn=run)

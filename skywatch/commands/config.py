"""`skywatch config`: show the settings in effect and where each came from, or check them for mistakes."""

from __future__ import annotations

import argparse
import os


def run(a: argparse.Namespace) -> int:
    from .. import config
    cfg = a.config            # loaded by the CLI
    src = cfg.source
    if a.action == "show":
        print(f"config file: {cfg.path or 'none (skywatch.toml or config/skywatch.toml)'}\n")
        for name, k in config.KEYS.items():
            v = os.environ.get(k.env)
            print(f"{name:<30} {v or '(default)':<28} {src.get(k.env, '') if v else ''}".rstrip())
        for k, v in cfg.fusion.items():
            print(f"{'fusion.' + k:<30} {v!s:<28} {cfg.path}")
        print()
        for s in config.ENV_ONLY:   # names only, never values
            if os.environ.get(s):
                print(f"{s:<30} {'(set)':<28} {src.get(s, '')}".rstrip())
    wrong = config.problems()
    for w in wrong:
        print(f"problem: {w}")
    if a.action == "check" and not wrong:
        print(f"ok: {cfg.path or 'no config file'}, {len(src)} settings in effect")
    return 1 if wrong else 0


def register(sub) -> None:
    p = sub.add_parser("config", help="show the settings in effect and their source, or check them")
    p.add_argument("action", choices=["show", "check"])
    p.set_defaults(fn=run)

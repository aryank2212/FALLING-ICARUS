"""`skywatch audit`: show or verify the analyst audit log (hash-chained JSONL)."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..agent.integrity import load_or_create_key
    from ..dashboard.security import AuditLog
    path = Path(a.data_dir) / "audit.jsonl"
    if not path.exists():
        print(f"no audit log at {path}")
        return 1
    pem = Path(a.data_dir) / "keys" / "report_signing.pem"
    log = AuditLog(path, load_or_create_key(pem) if pem.exists() else None)
    v = log.verify()
    if a.verify:
        print(("OK: " if v["ok"] else "BROKEN: ") + (f"{v['entries']} entries, head {v['head'][:16]}" if v["ok"]
                                                   else f"at entry {v['broken_at']} ({v['reason']})"))
        if v["ok"] and not v.get("anchored"):
            print("note: the end of this log is not signed, so removed entries at the end would not be noticed")
        return 0 if v["ok"] else 1
    for e in log.entries(a.tail):
        t = dt.datetime.fromtimestamp(e["ts"], dt.UTC).strftime("%Y-%m-%d %H:%M:%S")
        line = (f"{e['seq']:>6} {t} {e.get('actor', '?'):<16} {e.get('method', ''):<6} {e.get('status', ''):<4} "
                f"{e.get('path', '')} {e.get('detail', '')}")
        print("".join(c if c.isprintable() else "?" for c in line))   # a path may hold terminal control codes
    if not v["ok"]:
        print(f"WARNING: chain broken at entry {v['broken_at']} ({v['reason']})")
    return 0


def register(sub) -> None:
    from ..config import data_dir
    p = sub.add_parser("audit", help="show or verify the analyst audit log")
    p.add_argument("--data-dir", default=data_dir())
    p.add_argument("--tail", type=int, default=50)
    p.add_argument("--verify", action="store_true", help="check the hash chain; exit 1 if broken")
    p.set_defaults(fn=run)

"""`skywatch db`: migrate, inspect or export the case database (<data_dir>/cases.sqlite)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..storage import SchemaTooNew, Store
    try:
        st = Store(Path(a.data_dir) / "cases.sqlite")
    except SchemaTooNew as e:
        print(f"error: {e}")
        return 2
    if a.import_legacy:
        print("imported", st.import_legacy(Path(a.data_dir)))
    if a.export_incidents:
        Path(a.export_incidents).write_text(json.dumps(st.incidents(limit=1_000_000), indent=1))
        print(f"wrote {a.export_incidents}")
    print(json.dumps(st.stats(), indent=2))
    return 0


def register(sub) -> None:
    from ..config import data_dir
    p = sub.add_parser("db", help="migrate / inspect / export the case database")
    p.add_argument("--data-dir", default=data_dir())
    p.add_argument("--import-legacy", action="store_true", help="import reports/*.json and feedback.jsonl (once)")
    p.add_argument("--export-incidents", metavar="FILE", help="write every persisted incident to a JSON file")
    p.set_defaults(fn=run)

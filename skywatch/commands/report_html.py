"""`skywatch report-html`: turn a signed report JSON into a standalone HTML file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..agent.html_report import render_html
    from ..agent.integrity import verify_report
    rep = json.loads(Path(a.report).read_text())
    v = verify_report(rep, a.trust or None)
    out = a.out or str(Path(a.report).with_suffix(".html"))
    Path(out).write_text(render_html(rep, v, a.verdict))
    print(f"wrote {out} (signature {'valid' if v['valid'] else 'NOT valid'})")
    return 0


def register(sub) -> None:
    p = sub.add_parser("report-html", help="standalone HTML export of a signed report JSON")
    p.add_argument("report")
    p.add_argument("--out")
    p.add_argument("--verdict", help="analyst verdict to show beside (not inside) the signed record")
    p.add_argument("--trust", action="append", help="trusted public key (base64); repeatable")
    p.set_defaults(fn=run)

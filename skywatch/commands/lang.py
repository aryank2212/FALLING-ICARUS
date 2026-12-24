"""`skywatch lang`: offline script and language hints for a caption or OCR'd sign."""

from __future__ import annotations

import argparse
import json
import sys


def run(a: argparse.Namespace) -> int:
    from ..osint.language import detect
    text = " ".join(a.text) if a.text else sys.stdin.read()
    r = detect(text)
    if a.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
        return 0
    print("scripts:", ", ".join(f"{k} {v:.0%}" for k, v in r["scripts"].items()) or "none")
    for lang in r["languages"]:
        print(f"  {lang['name']} ({lang['lang']}) {lang['score']:.2f}: {'; '.join(lang['evidence'])}")
    print(f"confidence: {r['confidence']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("lang", help="offline script/language hints for text (caption, sign)")
    p.add_argument("text", nargs="*", help="text (or read stdin)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=run)

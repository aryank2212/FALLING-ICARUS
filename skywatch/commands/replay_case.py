"""`skywatch replay-case`: re-run a recorded investigation offline (see agent/transcript.py)."""

from __future__ import annotations

import argparse


def run(a: argparse.Namespace) -> int:
    from ..agent import transcript as tr
    from ..agent.investigator import replay_investigation
    bad = 0
    for path in a.transcripts:
        doc = tr.load(path)
        try:
            rep = replay_investigation(doc)
        except tr.ReplayError as e:
            print(f"{path}: {e}")
            bad += 1
            continue
        view = tr.stable_view(rep.to_dict())
        if a.update:
            doc["expected"] = view
            tr.save(doc, path)
            print(f"{path}: expected report updated")
        elif a.check:
            changes = tr.diff(doc["expected"], view)
            bad += bool(changes)
            print(f"{path}: " + ("same report" if not changes else f"{len(changes)} difference(s)"))
            print("".join(f"  {c}\n" for c in changes[:20]), end="")
        else:
            print(rep.markdown())
    return 1 if bad else 0


def register(sub) -> None:
    p = sub.add_parser("replay-case", help="re-run recorded investigations offline (no model, no network)")
    p.add_argument("transcripts", nargs="+")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="fail if the report differs from the recorded one")
    g.add_argument("--update", action="store_true", help="accept the current report as the expected one")
    p.set_defaults(fn=run)

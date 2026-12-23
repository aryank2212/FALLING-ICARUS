"""`skywatch investigate-url`: the agent verifies a public URL against a claim (signed report)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..agent.brain import make_brain
    from ..agent.integrity import default_key_path, load_or_create_key, sign_report
    from ..agent.verify_case import investigate_url
    rep = investigate_url(a.url, a.claim, a.claimed_time, brain=make_brain(a.brain), out_dir=a.out_dir)
    d = sign_report(rep.to_dict(), load_or_create_key(default_key_path()))
    rep.signed_at, rep.signature = d["signed_at"], d["signature"]
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(d, default=str))
    print(rep.markdown())
    return 0


def register(sub) -> None:
    p = sub.add_parser("investigate-url", help="agent verifies a PUBLIC url against a claim (signed, cited report)")
    p.add_argument("url")
    p.add_argument("--claim", help="what the post claims, e.g. 'flood in the city centre this morning'")
    p.add_argument("--claimed-time", help="ISO time the post claims")
    p.add_argument("--brain", help="gemini | ollama | scripted (default: $SKYWATCH_BRAIN or scripted)")
    p.add_argument("--out-dir", default="data/runtime/verify")
    p.add_argument("--json-out", help="also write the signed report JSON here")
    p.set_defaults(fn=run)

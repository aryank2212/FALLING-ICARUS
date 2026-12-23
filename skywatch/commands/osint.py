"""`skywatch osint`: run an OSINT case on anything (#57). `skywatch brains`: which AI models are usable.

    skywatch osint https://x.com/user/status/1234 example.com "caption text" --file photo.jpg --scene public
    skywatch osint --file clip.mp4 --claimed-place "Kharkiv" --claimed-time 2026-03-01T10:00Z --agent
    skywatch brains
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..osint.case import CaseInput, run_case
    files = [(Path(f), Path(f).name) for f in a.file or []]
    for p, _ in files:
        if not p.is_file():
            print(f"error: no such file: {p}")
            return 2
    shadow = None
    if a.shadow_elevation is not None:
        if not a.shadow_utc:
            print("error: --shadow-elevation needs --shadow-utc")
            return 2
        shadow = {"utc": a.shadow_utc, "elevation_deg": a.shadow_elevation, "shadow_azimuth_deg": a.shadow_azimuth}
    inp = CaseInput(text=" ".join(a.inputs), files=files, claimed_place=a.claimed_place, claimed_time=a.claimed_time,
                    scene=a.scene, hide_addresses=a.hide_addresses, deep=a.deep, online=not a.offline, shadow=shadow,
                    ocr_langs=a.ocr_lang or None)
    if not inp.text.strip() and not files:
        print("error: give links, domains, IPs or text, and/or --file")
        return 2
    rep = run_case(inp, a.out)
    d = rep.to_dict()
    case_dir = Path(a.out) / rep.case_id
    if a.agent:
        from ..agent.case_agent import investigate_case
        try:
            r = investigate_case(d, case_dir, kind=a.brain).to_dict()
        except RuntimeError as e:
            print(f"error: {e}")
            return 2
        d["agent_report"] = r
    if a.json:
        print(json.dumps(d, indent=2, default=str))
        return 0
    print(f"{rep.case_id}  ({rep.timings.get('total')} s)  scene: {rep.scene.get('declared')} -> location tools {rep.scene.get('location_tools')}")
    for m in rep.media:
        items = [m] + m.get("keyframes", [])
        for it in items:
            md = it.get("metadata") or {}
            ocr = (it.get("ocr") or {}).get("text", "").replace("\n", " | ")
            print(f"  {it['id']} {it.get('original_name', '')}: {md.get('device') or ''} {('GPS ' + str(md.get('gps'))) if md.get('gps') else ''}")
            if ocr:
                print(f"     text: {ocr[:160]}")
    pri = rep.location.get("country_priors") or []
    if pri:
        print("country priors: " + ", ".join(f"{p['name']} {p['share']:.0%}" for p in pri[:4]))
    for c in (rep.location.get("candidates") or [])[:6]:
        print(f"  [{c['score']:.1f}] {c['kind']:<16} {c['label'][:70]}  {c['lat']:.5f},{c['lon']:.5f} ±{c['radius_m'] / 1000:.1f} km")
    for n in rep.location.get("notes") or []:
        print(f"  note: {n}")
    if rep.time.get("events"):
        print("timeline:")
        for ev in rep.time["events"][:12]:
            print(f"  {ev['utc'] or '?':<26} {ev['what'][:90]}")
    for f in rep.findings:
        print(f"* [{f['area']}] {f['detail'][:150]}")
    for w in rep.warnings[:8]:
        print(f"  warning: {w}")
    if a.agent:
        r = d["agent_report"]
        print(f"\nagent ({r['brain']}): {r['classification']} ({r['confidence']:.2f})\n  {r['summary'][:600]}")
        if r.get("location"):
            loc = r["location"]
            print(f"  location: {loc['place']} {loc['lat']:.5f},{loc['lon']:.5f} ±{loc['radius_m'] / 1000:.1f} km (conf {loc['confidence']:.2f})")
    print(f"\nfull case: {case_dir / 'case.json'}")
    return 0


def brains(a: argparse.Namespace) -> int:
    from ..agent.brain import brain_status
    st = brain_status()
    if a.json:
        print(json.dumps(st, indent=2))
        return 0
    for b in st["brains"]:
        mark = "ok " if b["available"] else "-- "
        extra = f" (vision helper: {b['vision_helper']})" if b.get("vision_helper") else ""
        print(f"{mark}{b['kind']:<9} {b.get('model') or '':<28}{extra}  {b.get('needs') or b.get('quality') or b.get('note') or ''}")
    print(f"recommended: {st['recommended']}   (SKYWATCH_BRAIN default: {st['default']})")
    return 0


def register(sub) -> None:
    from ..config import data_dir
    p = sub.add_parser("osint", help="OSINT case on anything: images, videos, posts, links, domains, IPs, captions")
    p.add_argument("inputs", nargs="*", help="URLs, domains, IP addresses and/or free text (quote it)")
    p.add_argument("--file", action="append", help="image or video file (repeatable)")
    p.add_argument("--claimed-place")
    p.add_argument("--claimed-time", help="ISO 8601 with timezone")
    p.add_argument("--scene", choices=["public", "private", "unsure"], default="unsure",
                   help="declare the scene of the media: location search and GPS are used only for public scenes")
    p.add_argument("--hide-addresses", action="store_true", help="coarsen places to ~1 km")
    p.add_argument("--deep", action="store_true", help="also check lookalike domains (many DNS queries)")
    p.add_argument("--offline", action="store_true", help="no network: local analysis only")
    p.add_argument("--ocr-lang", action="append", help="force Tesseract languages, e.g. hin, rus, ara, chi_sim")
    p.add_argument("--shadow-utc", help="UTC time for a shadow measurement")
    p.add_argument("--shadow-elevation", type=float, help="sun elevation from the shadow, degrees")
    p.add_argument("--shadow-azimuth", type=float, help="direction the shadow points, degrees (needs a known camera heading)")
    p.add_argument("--agent", action="store_true", help="let the AI agent reason over the evidence and verify leads")
    p.add_argument("--brain", default="auto", choices=["auto", "claude", "gemini", "ollama", "scripted"])
    p.add_argument("--out", default=f"{data_dir()}/cases")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=run)
    b = sub.add_parser("brains", help="which reasoning models (Claude, Gemini, Ollama) are usable here")
    b.add_argument("--json", action="store_true")
    b.set_defaults(fn=brains)

"""SKYWATCH command line.

  skywatch demo                      synthetic scenario -> fusion -> agent reports -> dashboard
  skywatch demo --read-only          the same as a demo for others: replays the session, refuses changes
  skywatch sim --seed 7 --out s.json
  skywatch serve --scenario s.json | --session DIR [--live --lat .. --lon ..]
  skywatch investigate --scenario s.json [--incident INC-0001] [--brain gemini]
  skywatch eval                      benchmark (tune on dev seeds, report on held-out seeds)
  skywatch record-adsb --lat .. --lon .. --minutes 60 --out data/runtime/session/adsb.jsonl
  skywatch extract-audio rec.wav --node phone-1 --t0 <unix> --out data/runtime/session/events.jsonl
  skywatch eval-real --session DIR   metrics on hand-labelled real recordings
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .config import data_dir


def _world(args: argparse.Namespace):
    from .ingest.replay import load_session
    from .sim.synthetic import generate
    if getattr(args, "session", None):
        return load_session(args.session)
    if getattr(args, "scenario", None):
        return load_session(args.scenario)
    return generate(seed=getattr(args, "seed", 7))


def _params(path: str | None, fusion: dict[str, Any] | None = None):
    """Tuned parameters from an eval_results.json, with the [fusion] section of the config file on top. A file
    named on the command line is used as it is."""
    from .fusion.matcher import FusionParams
    if path and Path(path).exists():
        return FusionParams.from_dict(json.loads(Path(path).read_text()).get("best_params", {}))
    tuned = Path("eval_results.json")
    best = json.loads(tuned.read_text()).get("best_params", {}) if tuned.exists() else {}
    return FusionParams.from_dict({**best, **(fusion or {})})


def cmd_sim(a: argparse.Namespace) -> int:
    from .sim.synthetic import generate
    sc = generate(seed=a.seed, duration_s=a.minutes * 60)
    sc.save(a.out)
    print(f"wrote {a.out}: {len(sc.stations)} nodes, {len(sc.tracks)} ADS-B tracks, {len(sc.events)} events, "
          f"{len(sc.hidden_tracks)} hidden (non-ADS-B) objects")
    return 0


def _is_synthetic(world: Any) -> bool:
    return bool((getattr(world, "context", None) or {}).get("synthetic"))


def _read_only_defaults(a: argparse.Namespace) -> None:
    """A demo must not touch real data or spend API money by accident."""
    if a.data_dir is None:
        import tempfile
        a.data_dir = tempfile.mkdtemp(prefix="skywatch-demo-")
    a.brain = a.brain or "scripted"


def _serve(world, a: argparse.Namespace) -> int:
    import uvicorn

    from . import config, log
    from .dashboard.app import create_app
    log.setup()
    lg = log.get_logger("server")
    for why in config.problems():
        lg.warning("setting ignored or wrong: %s", why)
    loopback = a.host in ("127.0.0.1", "localhost", "::1")
    auth = (not loopback or a.auth) and not a.no_auth
    if a.read_only and not a.auth and _is_synthetic(world):
        auth = False   # made for anyone to look at, and there is nothing to change
    elif a.read_only and not loopback:
        lg.warning("this recording shows where its sensor nodes are%s",
                   "; login stays on (--no-auth opens it to everyone)" if auth else ", and anyone who can reach this port can see it")
    if a.no_auth and not loopback and not a.read_only:
        lg.warning("--no-auth on a network address: anyone who can reach this port can act as an analyst")
    app = create_app(world, _params(a.params, a.config.fusion), a.data_dir, a.brain, auth=auth, read_only=a.read_only)
    if auth:
        from .dashboard.security import load_or_create_token
        src = "$SKYWATCH_DASHBOARD_TOKEN" if os.environ.get("SKYWATCH_DASHBOARD_TOKEN") else f"{a.data_dir}/keys/dashboard_token"
        load_or_create_token(Path(a.data_dir))
        lg.info("analyst login required; token in %s", src)
    if getattr(a, "live", False):
        engine = app.state.sky.engine
        if engine.params_version is not None:
            if a.params:   # asked for on the command line: that wins over what was applied in the dashboard
                engine.set_params(_params(a.params))
                app.state.sky.params = engine.params
            lg.info("fusion parameters: version %s, set in the dashboard%s", engine.params_version,
                    "; the [fusion] section of the config file is not used" if a.config.fusion and not a.params else "")
        _start_live_adsb(app, a)
    kw = {}
    if a.ssl_cert and a.ssl_key:
        kw = {"ssl_certfile": a.ssl_cert, "ssl_keyfile": a.ssl_key}
    scheme = "https" if kw else "http"
    lg.info("SKYWATCH dashboard: %s://%s:%s/   phone node: %s://%s:%s/node", scheme, a.host, a.port, scheme, a.host, a.port)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", log_config=None, **kw)
    lg.info("stopped")
    return 0


def _start_live_adsb(app, a: argparse.Namespace) -> None:
    from .config import setting
    from .ingest.adsb import AdsbPoller, AdsbStore
    from .ingest.live_adsb import AdsbIngester
    from .log import get_logger
    state = app.state.sky
    store = AdsbStore(setting("SKYWATCH_DB", Path(a.data_dir) / "skywatch.sqlite"))
    ingester = AdsbIngester(state.engine, AdsbPoller(a.lat, a.lon, a.radius_km), store)
    state.engine.attach_adsb(store)
    state.engine.start(state.live_tick)
    ingester.start()
    get_logger("adsb").info("live polling", extra={"provider": ingester.primary, "fallback": ingester.fallback or "none",
                                                   "radius_km": a.radius_km})


def cmd_serve(a: argparse.Namespace) -> int:
    if a.read_only:
        _read_only_defaults(a)
    a.data_dir = a.data_dir or data_dir()
    if a.live:
        from .ingest.replay import Session
        from .models import Station
        stations = [Station("home", a.lat, a.lon)]
        if a.session or a.scenario:
            stations = _world(a).stations   # live mode records its own events: only the node positions carry over
            print(f"live mode: using the {len(stations)} node positions from the recording, not its events")
        world: Any = Session(stations, [], [], {}, "live")
    else:
        world = _world(a)
    return _serve(world, a)


def cmd_demo(a: argparse.Namespace) -> int:
    from .agent.brain import make_brain
    from .agent.investigator import investigate_incident
    from .pipeline import run_fusion
    from .sim.synthetic import generate
    if a.read_only:
        _read_only_defaults(a)
    a.data_dir = a.data_dir or data_dir()
    sc: Any = _world(a) if a.session or a.scenario else generate(seed=a.seed)
    p = _params(a.params, a.config.fusion)
    t = time.time()
    out = run_fusion(sc.stations, sc.tracks, sc.events, p, weather=(sc.context or {}).get("weather"))
    n = {s: sum(r.status == s for r in out.results) for s in ("matched", "unknown", "noise")}
    print(f"fusion: {len(sc.events)} events in {time.time() - t:.1f}s -> {n}; {len(out.incidents)} incidents; "
          f"{sum(len(c.stations) > 1 for c in out.chains)} multi-node chains")
    reports = Path(a.data_dir) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    from .agent.integrity import load_or_create_key, sign_report
    key = load_or_create_key(Path(a.data_dir) / "keys" / "report_signing.pem")  # same key the dashboard uses
    top = len(out.incidents) if a.read_only and a.investigate is None else 3 if a.investigate is None else a.investigate
    for inc in out.incidents[:top]:   # visitors of a read-only demo cannot start an investigation themselves
        rep = investigate_incident(inc, out, sc, brain=make_brain(a.brain))
        d = sign_report(rep.to_dict(), key)
        rep.signed_at, rep.signature = d["signed_at"], d["signature"]
        (reports / f"{inc.event_ids[0]}.json").write_text(json.dumps(d, default=str))
        (reports / f"{inc.event_ids[0]}.md").write_text(rep.markdown())
        print(f"  {inc.incident_id}: {rep.classification} ({rep.confidence:.2f}) via {rep.brain} in {rep.latency_s:.2f}s")
    if a.no_serve:
        return 0
    return _serve(sc, a)


def cmd_investigate(a: argparse.Namespace) -> int:
    from .agent.brain import make_brain
    from .agent.investigator import investigate_incident
    from .pipeline import run_fusion
    w = _world(a)
    out = run_fusion(w.stations, w.tracks, w.events, _params(a.params, a.config.fusion),
                     weather=(getattr(w, "context", None) or {}).get("weather"))
    if not out.incidents:
        print("no incidents")
        return 0
    inc = next((i for i in out.incidents if i.incident_id == a.incident), out.incidents[0])
    rep = investigate_incident(inc, out, w, brain=make_brain(a.brain), offline=not a.online, record=a.record)
    print(rep.markdown())
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from .eval.benchmark import main
    return main(a.rest)


def cmd_record(a: argparse.Namespace) -> int:
    from .ingest.adsb import record
    record(a.lat, a.lon, a.radius_km, a.minutes, a.out, a.provider)
    return 0


def cmd_extract(a: argparse.Namespace) -> int:
    from .ingest.audio_events import extract_events, read_wav
    from .ingest.replay import save_events
    x, sr = read_wav(a.wav)
    evs = extract_events(x, sr, a.node, a.t0, threshold_db=a.threshold_db, backend=a.backend)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_events(evs, a.out)
    print(f"{len(evs)} events from {len(x) / sr / 60:.1f} min of audio -> {a.out}")
    for e in evs:
        print(f"  {e.event_id} t={e.t_obs:.1f} {e.top_class} snr={e.snr_db} dB dur={e.duration_s}s")
    print("Add a 'truth' field to each line (adsb:<icao24> | unknown:<class> | noise:<kind>) for eval-real.")
    return 0


def cmd_eval_real(a: argparse.Namespace) -> int:
    from .eval.metrics import evaluate
    from .ingest.replay import load_session
    from .pipeline import run_fusion
    w = load_session(a.session)
    out = run_fusion(w.stations, w.tracks, w.events, _params(a.params, a.config.fusion), weather=(getattr(w, "context", None) or {}).get("weather"))
    labelled = [e for e in w.events if e.truth]
    if not labelled:
        print("no labelled events (add 'truth' to events.jsonl)")
        return 1
    by_id = {r.event_id: r for r in out.results}
    results = [by_id[e.event_id] for e in labelled if e.event_id in by_id]
    if len(results) < len(labelled):
        print(f"warning: {len(labelled) - len(results)} labelled events have no fusion result "
              "(is their node in stations.json?); they are not scored", file=sys.stderr)
    print(json.dumps(evaluate(labelled, results).to_dict(), indent=2))
    return 0


def cmd_photo(a: argparse.Namespace) -> int:
    from .agent.brain import make_brain
    from .agent.photo import investigate_photo
    texts = list(a.text or [])
    for f in a.text_file or []:
        texts.append(Path(f).read_text()[:4000])
    from .agent.integrity import default_key_path, load_or_create_key
    rep = investigate_photo(a.image, texts, brain=make_brain(a.brain), offline=a.offline, out_dir=a.out_dir,
                            signing_key=load_or_create_key(default_key_path()))
    print(rep.markdown())
    return 0


def _parse_region(s: str) -> tuple[float, float, float, float]:
    v = [float(x) for x in s.split(",")]
    if len(v) != 4 or not all(0 <= x <= 1 for x in v):
        raise argparse.ArgumentTypeError("region must be x0,y0,x1,y1 with values in 0..1")
    return v[0], v[1], v[2], v[3]


def cmd_clean(a: argparse.Namespace) -> int:
    from .imaging.clean import enhance, privacy_clean
    from .imaging.core import load
    im, md = load(a.image)
    out = Path(a.out or Path(a.image).with_suffix(".clean.jpg"))
    if a.enhance:
        enhance(im, a.enhance).save(out, quality=92)
        print(f"enhanced ({a.enhance}) -> {out}  (metadata not carried over)")
        return 0
    from .imaging.clean import PeopleDetectorUnavailable
    try:
        r = privacy_clean(im, list(md.fields), a.region, blur_faces=not a.no_faces, people=a.people)
    except PeopleDetectorUnavailable as e:
        print(f"error: {e}")
        return 2
    r.image.save(out, quality=92)
    print(f"privacy-cleaned -> {out}")
    print(f"  metadata removed: {', '.join(r.metadata_removed) or 'none present'}; GPS removed: {md.has_gps}")
    print(f"  faces blurred: {r.faces_blurred}; regions blurred: {r.regions_blurred}")
    print("  check the result: detection misses some profile, tiny or occluded faces")
    return 0


def cmd_domain(a: argparse.Namespace) -> int:
    from .osint.domain import domain_report
    print(json.dumps(domain_report(a.domain, with_ct=not a.no_ct).to_dict(), indent=2))
    return 0


def cmd_link(a: argparse.Namespace) -> int:
    from .osint.links import analyze
    print(json.dumps(analyze(a.url, fetch=not a.no_fetch).to_dict(), indent=2))
    return 0


def cmd_archive(a: argparse.Namespace) -> int:
    from .osint.archive import archive_report
    print(json.dumps(archive_report(a.url, when=a.when, with_timeline=not a.no_timeline).to_dict(), indent=2))
    return 0


def cmd_provenance(a: argparse.Namespace) -> int:
    from .osint.provenance import analyze_provenance
    print(json.dumps(analyze_provenance(a.file).to_dict(), indent=2))
    return 0


def cmd_forensics(a: argparse.Namespace) -> int:
    from .osint.forensics import analyze_forensics
    print(json.dumps(analyze_forensics(a.file, a.out_dir).to_dict(), indent=2))
    return 0


def cmd_verify_post(a: argparse.Namespace) -> int:
    from .osint.post import verify_post
    rep = verify_post(a.url, a.media, a.claimed_time, a.claimed_place, with_archive=not a.no_archive)
    print(json.dumps(rep.to_dict(), indent=2, default=str))
    return 0


def cmd_keygen(a: argparse.Namespace) -> int:
    from .agent.integrity import default_key_path, key_id, load_or_create_key, public_b64
    path = Path(a.path) if a.path else default_key_path()
    existed = path.exists()
    pub = load_or_create_key(path).public_key()
    print(f"{'existing' if existed else 'created'} signing key: {path} (keep it private; it is git-ignored under data/)")
    print(f"key id:     {key_id(pub)}")
    print(f"public key: {public_b64(pub)}   (share this so others can check your reports)")
    return 0


def cmd_verify_report(a: argparse.Namespace) -> int:
    from .agent.integrity import verify_report
    res = verify_report(json.loads(Path(a.report).read_text()), a.trust or None)
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 2


def main(argv: list[str] | None = None) -> int:
    from . import config
    try:
        cfg = config.load()
    except config.ConfigError as e:
        print(f"skywatch: {e}", file=sys.stderr)
        return 2
    setting = config.setting
    ap = argparse.ArgumentParser(prog="skywatch", description="Passive airspace awareness with unidentified event triage")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def serve_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--host", default=setting("SKYWATCH_HOST", "127.0.0.1"))
        p.add_argument("--port", type=int, default=setting("SKYWATCH_PORT", 8000))
        p.add_argument("--data-dir", help=f"default: {config.data_dir()}, or a new temporary folder with --read-only")
        p.add_argument("--params", help="eval_results.json with tuned best_params (default: ./eval_results.json if present)")
        p.add_argument("--brain", help="scripted | gemini | ollama (default: $SKYWATCH_BRAIN or scripted)")
        p.add_argument("--ssl-cert")
        p.add_argument("--ssl-key")
        p.add_argument("--auth", action="store_true", help="require analyst login even on loopback")
        p.add_argument("--read-only", action="store_true", help="a demo anyone may look at: shows the recording, refuses every change")
        p.add_argument("--no-auth", action="store_true", help="never require login (not recommended off loopback)")

    p = sub.add_parser("demo", help="end-to-end synthetic demo, no hardware or keys needed")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--session", help="replay this recorded session instead of a synthetic one")
    p.add_argument("--scenario", help="replay this scenario file (from skywatch sim)")
    p.add_argument("--investigate", type=int, help="investigate the top N incidents up front (default: 3; all with --read-only)")
    p.add_argument("--no-serve", action="store_true")
    serve_opts(p)
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("sim", help="generate a synthetic scenario")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--out", default="data/runtime/scenario.json")
    p.set_defaults(fn=cmd_sim)

    p = sub.add_parser("serve", help="dashboard over a scenario, a recorded session, or live ADS-B")
    p.add_argument("--scenario")
    p.add_argument("--session")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--live", action="store_true", help="poll live ADS-B around --lat/--lon")
    p.add_argument("--lat", type=float, default=setting("SKYWATCH_LAT"))
    p.add_argument("--lon", type=float, default=setting("SKYWATCH_LON"))
    p.add_argument("--radius-km", type=float, default=setting("SKYWATCH_RADIUS_KM", 40))
    serve_opts(p)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("investigate", help="run the agent on one incident and print the report")
    p.add_argument("--scenario")
    p.add_argument("--session")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--incident")
    p.add_argument("--brain")
    p.add_argument("--params")
    p.add_argument("--online", action="store_true", help="let tools call public APIs (default: offline context)")
    p.add_argument("--record", metavar="FILE", help="save a transcript that `skywatch replay-case` can re-run offline")
    p.set_defaults(fn=cmd_investigate)

    p = sub.add_parser("eval", help="benchmark on synthetic dev/test seeds")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("record-adsb", help="record ADS-B ground truth to JSONL")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--radius-km", type=float, default=40)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--provider")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_record)

    p = sub.add_parser("extract-audio", help="extract acoustic events from a 16-bit WAV")
    p.add_argument("wav")
    p.add_argument("--node", required=True)
    p.add_argument("--t0", type=float, required=True, help="unix time of the first sample (UTC)")
    p.add_argument("--threshold-db", type=float, default=6.0)
    p.add_argument("--backend", default="auto", choices=["auto", "panns", "bands"])
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_extract)

    p = sub.add_parser("eval-real", help="metrics on a hand-labelled recorded session")
    p.add_argument("--session", required=True)
    p.add_argument("--params")
    p.set_defaults(fn=cmd_eval_real)

    p = sub.add_parser("photo", help="photo OSINT: find where an open-source image was taken")
    p.add_argument("image")
    p.add_argument("--text", action="append", help="accompanying text (caption, post); repeatable")
    p.add_argument("--text-file", action="append")
    p.add_argument("--brain", help="gemini (vision) | ollama (VL model) | scripted (metadata only)")
    p.add_argument("--offline", action="store_true", help="no network lookups")
    p.add_argument("--out-dir")
    p.set_defaults(fn=cmd_photo)

    p = sub.add_parser("clean", help="strip metadata and blur faces/regions, or enhance for reading")
    p.add_argument("image")
    p.add_argument("--out")
    p.add_argument("--region", action="append", type=_parse_region, help="extra area to blur: x0,y0,x1,y1 (0..1)")
    p.add_argument("--no-faces", action="store_true")
    p.add_argument("--people", choices=["off", "heads", "full"], default="off",
                   help="also blur detected people: head-and-shoulders or whole figure")
    p.add_argument("--enhance", choices=["text", "lowlight", "denoise"], help="enhance instead of privacy-clean")
    p.set_defaults(fn=cmd_clean)

    p = sub.add_parser("domain", help="domain OSINT: DNS, RDAP (personal data redacted), CT logs, hosting")
    p.add_argument("domain")
    p.add_argument("--no-ct", action="store_true", help="skip certificate transparency (crt.sh can be slow)")
    p.set_defaults(fn=cmd_domain)

    p = sub.add_parser("link", help="link analysis: safe redirect expansion and phishing indicators")
    p.add_argument("url")
    p.add_argument("--no-fetch", action="store_true", help="static checks only; never contact the link")
    p.set_defaults(fn=cmd_link)

    p = sub.add_parser("archive", help="web archive: closest snapshot and content timeline (Wayback)")
    p.add_argument("url")
    p.add_argument("--when", help="closest snapshot to YYYY[MM[DD[hhmmss]]]")
    p.add_argument("--no-timeline", action="store_true")
    p.set_defaults(fn=cmd_archive)

    p = sub.add_parser("provenance", help="content credentials (C2PA), AI-generation declarations, generator fingerprints")
    p.add_argument("file")
    p.set_defaults(fn=cmd_provenance)

    p = sub.add_parser("forensics", help="image forensics hints: JPEG quality, ELA and noise maps")
    p.add_argument("file")
    p.add_argument("--out-dir", help="write ELA and noise heatmaps here")
    p.set_defaults(fn=cmd_forensics)

    p = sub.add_parser("verify-post", help="verify a PUBLIC post/article: metadata, archive, media provenance, consistency")
    p.add_argument("url")
    p.add_argument("--media", action="append", help="local media file from the post (repeatable)")
    p.add_argument("--claimed-time", help="ISO time the post claims, e.g. 2026-11-30T08:00:00Z")
    p.add_argument("--claimed-place")
    p.add_argument("--no-archive", action="store_true")
    p.set_defaults(fn=cmd_verify_post)

    p = sub.add_parser("keygen", help="create (or show) the Ed25519 key used to sign reports")
    p.add_argument("--path", help="key file (default: $SKYWATCH_SIGNING_KEY_FILE or data/runtime/keys/report_signing.pem)")
    p.set_defaults(fn=cmd_keygen)

    p = sub.add_parser("verify-report", help="check a report's evidence chain and signature; exit 0 only if valid")
    p.add_argument("report", help="report JSON file")
    p.add_argument("--trust", action="append", help="base64 public key you trust (repeatable)")
    p.set_defaults(fn=cmd_verify_report)

    from .commands import register_all
    register_all(sub)  # CLI plugins: skywatch/commands/*.py

    a = ap.parse_args(argv)
    a.config = cfg
    if a.cmd == "serve" and a.live and (a.lat is None or a.lon is None):
        ap.error("--live needs a position: --lat and --lon, SKYWATCH_LAT and SKYWATCH_LON, or [station] lat and lon in skywatch.toml")
    if a.cmd == "serve" and a.live and a.read_only:
        ap.error("--read-only shows a recording; it cannot be combined with --live")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

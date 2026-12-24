"""Running a station: config file, health and metrics, logs, alert channels, backups."""

import hashlib
import hmac
import json
import logging
import os
import sqlite3
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from skywatch import config
from skywatch.alerts import AlertConfig, Alerter
from skywatch.backup import create, restore
from skywatch.cli import main
from skywatch.dashboard.app import create_app
from skywatch.ingest.adsb import AdsbStore
from skywatch.ingest.node_protocol import sign
from skywatch.ingest.replay import Session
from skywatch.models import Station

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- config
def _load(tmp_path, toml="", env=None, dotenv=""):
    if toml:
        (tmp_path / "skywatch.toml").write_text(toml)
    if dotenv:
        (tmp_path / ".env").write_text(dotenv)
    e = dict(env or {})
    return config.load(e, tmp_path), e


def test_precedence_and_sources(tmp_path):
    cfg, e = _load(tmp_path, '[station]\nlat = 1\nlon = 2.5\n[adsb]\nprovider = "opensky"\n[agent]\nbrain = "ollama"\n',
                   {"SKYWATCH_LAT": "50", "ADSB_PROVIDER": ""}, "SKYWATCH_BRAIN='gemini'\n# x\nGEMINI_API_KEY=k\n")
    assert (e["SKYWATCH_LAT"], e["SKYWATCH_LON"], e["SKYWATCH_BRAIN"], e["ADSB_PROVIDER"]) == ("50", "2.5", "gemini", "opensky")
    assert cfg.source["SKYWATCH_LAT"] == "environment" and cfg.source["SKYWATCH_BRAIN"] == ".env"
    assert cfg.source["ADSB_PROVIDER"].endswith("skywatch.toml")        # set but empty counts as not set


@pytest.mark.parametrize("toml, message", [
    ("[station]\nlatt = 1", "did you mean station.lat"),
    ("[station]\nlat = 91", "between -90 and 90"),
    ('[station]\nlat = "52"', "must be a number"),
    ("[server]\nport = 80.5", "whole number"),
    ("[agent]\noffline = 1", "true or false"),
    ('[adsb]\nprovider = "flightradar"', "one of adsb.lol"),
    ('[agent]\ngemini_api_key = "x"', "do not belong in this file"),
    ('[alerts]\nslack = "https://x"', "do not belong in this file"),
    ("[fusion]\nnull_priorr = 1", "did you mean null_prior"),
    ("[fusion]\none_to_one = 1", "true or false"),
    ("lat = 1", "outside any section"),
    ("[station", "skywatch.toml"),
])
def test_mistakes_in_the_file_are_errors(tmp_path, toml, message):
    with pytest.raises(config.ConfigError, match=message.replace(".", r"\.")):
        _load(tmp_path, toml)


def test_example_file_is_valid_with_everything_switched_on(tmp_path):
    text = (ROOT / "config/skywatch.example.toml").read_text()
    on = "\n".join(ln[2:] if ln.startswith("# ") and " = " in ln.split("#")[1] else ln for ln in text.splitlines())
    values, fusion = config.read_toml(_write(tmp_path / "x.toml", on))
    assert set(values) == {k.env for n, k in config.KEYS.items() if n not in ("agent.ollama_vision_model", "agent.ollama_num_ctx", "adsb.database")}
    assert fusion["null_prior"] == 0.25


def _write(p, text):
    p.write_text(text)
    return p


def test_secret_files_and_dashboard_settings(tmp_path):
    saved = _write(tmp_path / "settings.env", "SKYWATCH_BRAIN=auto\nGEMINI_API_KEY=new\n")
    cfg, e = _load(tmp_path, env={"SKYWATCH_ENV_FILE": str(saved), "SKYWATCH_BRAIN": "scripted", "GEMINI_API_KEY": "old",
                                  "ANTHROPIC_API_KEY_FILE": str(_write(tmp_path / "s", "sk-1\n"))})
    assert e["SKYWATCH_BRAIN"] == "auto" and e["GEMINI_API_KEY"] == "new"    # saved in the dashboard after the container was made
    assert e["ANTHROPIC_API_KEY"] == "sk-1"
    with pytest.raises(config.ConfigError, match="no such file"):
        _load(tmp_path, env={"SKYWATCH_CONFIG": "/nope.toml"})


def test_problems_in_environment_values():
    assert config.problems({"SKYWATCH_LAT": "x", "SKYWATCH_ALERT_NTFY": "http://ntfy.sh/a"}) == [
        "SKYWATCH_LAT must be a number, not 'x'", "station.lat and station.lon must be set together",
        "SKYWATCH_ALERT_NTFY must be an https:// address"]
    assert config.problems({"SKYWATCH_RETENTION_DAYS": ""}) == []


def test_cli_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", {**os.environ, "GEMINI_API_KEY": "very-secret"})
    (tmp_path / "skywatch.toml").write_text("[station]\nlat = 52\nlon = 5\n[fusion]\nnull_prior = 0.3\n")
    assert main(["config", "check"]) == 0
    assert main(["config", "show"]) == 0
    out = capsys.readouterr().out
    assert "station.lat" in out and "fusion.null_prior" in out and "GEMINI_API_KEY" in out and "very-secret" not in out
    (tmp_path / "skywatch.toml").write_text("[station]\nlat = 520\n")
    assert main(["config", "check"]) == 2 and "between -90 and 90" in capsys.readouterr().err


# ---------------------------------------------------------------- health, metrics, logs
@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYWATCH_NODE_KEYS", "phone-9:k")
    app = create_app(Session([Station("home", 52.05, 5.15)], [], [], {}, "live"), data_dir=tmp_path, brain_kind="scripted", auth=True)
    app.state.sky.engine.attach_adsb(AdsbStore())
    return app


def _poll(app, *ago, rows=()):
    for a in ago:
        app.state.sky.engine.on_poll(time.time() - a, "sim", list(rows), None)


def test_health_and_readiness(live):
    c = TestClient(live, base_url="http://10.1.2.3:8000")      # a probe has no session and any address
    eng = live.state.sky.engine
    assert c.get("/healthz").status_code == 200
    r = c.get("/readyz")
    assert r.status_code == 503 and r.json()["checks"]["aircraft_data"] is False
    _poll(live, 90, 60, 30, 0)
    assert c.get("/readyz").status_code == 200
    eng.running, eng.ticked_at = True, time.monotonic() - 1000   # the worker thread hangs
    r = c.get("/healthz")
    assert r.status_code == 503 and r.json() == {"ok": False, "checks": {"database": True, "live_engine": False}}
    eng.ticked_at = time.monotonic()
    live.state.sky.store.close()
    assert c.get("/healthz").json()["checks"]["database"] is False


def test_probes_are_not_rate_limited(live):
    c = TestClient(live)
    assert {c.get("/healthz").status_code for _ in range(350)} == {200}


def test_metrics_need_a_token_and_count_a_real_incident(live, monkeypatch, caplog):
    c = TestClient(live)
    monkeypatch.setenv("SKYWATCH_METRICS_TOKEN", "t0k")
    assert c.get("/metrics").status_code == 401
    assert c.get("/metrics", headers={"Authorization": "Bearer nope"}).status_code == 401
    monkeypatch.setenv("SKYWATCH_METRICS_TOKEN", "")
    assert c.get("/metrics", headers={"Authorization": "Bearer "}).status_code == 401     # unset never matches
    monkeypatch.setenv("SKYWATCH_METRICS_TOKEN", "t0k")

    def scrape():
        r = c.get("/metrics", headers={"Authorization": "Bearer t0k"})
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain; version=0.0.4")
        return {k: float(v) for k, v in (ln.rsplit(" ", 1) for ln in r.text.splitlines() if not ln.startswith("#"))}
    before = scrape()
    _poll(live, 90, 60, 30, 0)
    p = {"v": 1, "node_id": "phone-9", "seq": 1, "nonce": "n1", "t": time.time() - 1, "lat": 52.05, "lon": 5.15,
         "audio": {"duration_s": 6, "snr_db": 9, "class_probs": {"drone": 0.95, "bird": 0.05}}}
    p["sig"] = sign(p, "k")
    assert c.post("/api/node/event", json=p).status_code == 200
    assert scrape()["skywatch_events_pending"] == 1
    with caplog.at_level(logging.INFO, "skywatch"):
        while live.state.sky.engine.tick(time.time() + 200):
            pass
    now = scrape()

    def grew(k):
        return now[k] - before.get(k, 0)
    assert grew('skywatch_events_decided_total{status="unknown"}') == 1
    assert grew('skywatch_incidents_opened_total{acoustic_class="drone"}') == 1
    assert now["skywatch_incidents_open"] == 1 and now["skywatch_events_pending"] == 0
    assert now['skywatch_node_last_event_timestamp_seconds{node="phone-9"}'] == pytest.approx(p["t"], abs=1)
    assert grew('skywatch_http_request_duration_seconds_count{method="POST",route="/api/node/event",status="200"}') == 1
    rec = next(r for r in caplog.records if r.getMessage() == "incident opened")
    assert rec.incident_id.startswith("INC-") and rec.node_id == "phone-9"
    # ids and unknown paths never become label values
    c.get("/api/reports/INC-1")
    c.get("/wp-admin.php")
    assert not any("INC-1" in k or "wp-admin" in k for k in scrape())


def test_histogram_buckets_are_cumulative():
    from skywatch import metrics
    n = len(metrics.REGISTRY)
    h = metrics.Histogram("x_seconds", "x", (1.0, 2.0))
    del metrics.REGISTRY[n:]
    for v in (0.5, 1.0, 1.5, 9):
        h.observe(v, a='q"\n')
    assert h.render().splitlines()[2:] == [
        r'x_seconds_bucket{a="q\"\n",le="1"} 2', r'x_seconds_bucket{a="q\"\n",le="2"} 3', r'x_seconds_bucket{a="q\"\n",le="+Inf"} 4',
        r'x_seconds_sum{a="q\"\n"} 12', r'x_seconds_count{a="q\"\n"} 4']


def test_log_lines_are_single_and_structured():
    from skywatch.log import JsonFormatter, TextFormatter
    r = logging.getLogger("skywatch.nodes").makeRecord("skywatch.nodes", logging.WARNING, "f", 1, "refused %s", ("a\nb\x1b[31m",),
                                                       None, extra={"node_id": "x\ny"})
    d = json.loads(JsonFormatter().format(r))
    assert d["logger"] == "nodes" and d["level"] == "warning" and d["node_id"] == "x\ny" and d["ts"].endswith("Z")
    t = TextFormatter().format(r)
    assert "\n" not in t and "\x1b" not in t and "WARNING [nodes] refused a\\nb" in t


# ---------------------------------------------------------------- alert channels
def _alerter(tmp_path, answers=None, **kw):
    got = []

    def handler(r):
        got.append(r)
        return httpx.Response((answers or {}).get(r.url.host, 200))
    return Alerter(AlertConfig(allow_private=True, **kw), tmp_path / "alerts.jsonl", transport=httpx.MockTransport(handler)), got


def test_discord_webhook_and_protected_ntfy(tmp_path):
    a, got = _alerter(tmp_path, ntfy="https://ntfy.example/t", ntfy_token="tk", discord="https://discord.com/api/webhooks/1/s",
                      webhook="https://hook.example/in", webhook_secret="shh")
    assert a.send_test()["ok"]
    by = {r.url.host: r for r in got}
    assert by["ntfy.example"].headers["authorization"] == "Bearer tk"
    assert json.loads(by["discord.com"].content)["allowed_mentions"] == {"parse": []}
    w = by["hook.example"]
    assert json.loads(w.content)["kind"] == "test"
    assert w.headers["x-skywatch-signature"] == "sha256=" + hmac.new(b"shh", w.content, hashlib.sha256).hexdigest()


def test_slack_text_cannot_mention_or_link(tmp_path):
    from skywatch.fusion.anomaly import Incident
    a, got = _alerter(tmp_path, slack="https://hooks.slack.com/services/x")
    a.send(Incident("INC-1", ["e"], ["<!channel>"], 0.0, 1.0, "drone", 0.9, False, 0.9, 52.0, 5.0))
    assert "&lt;!channel&gt;" in json.loads(got[0].content)["text"]


def test_feed_outage_is_reported_once_and_so_is_its_end(tmp_path):
    a, got = _alerter(tmp_path, webhook="https://hook.example/in")
    kinds = lambda: [json.loads(r.content)["kind"] for r in got]  # noqa: E731
    for silent in (10, 899, 901, 960):
        a.watch_feed(silent, False)
        a.flush_notices()
    assert kinds() == ["feed_down"]
    b, got_b = _alerter(tmp_path, webhook="https://hook.example/in")      # restarted during the outage: not said again,
    b.watch_feed(5, False)                                                # and not taken for the end of it either
    b.watch_feed(1000, False)
    b.flush_notices()
    assert got_b == []
    b.watch_feed(2, True)
    b.watch_feed(3, True)
    b.flush_notices()
    assert [json.loads(r.content)["kind"] for r in got_b] == ["feed_up"]


def test_undeliverable_outage_notice_is_retried_then_cancelled_by_recovery(tmp_path):
    answers = {"hook.example": 500}
    a, got = _alerter(tmp_path, answers, webhook="https://hook.example/in")
    a.watch_feed(1000, False)
    now = time.time()
    a.flush_notices(now)
    a.flush_notices(now + 30)
    assert len(got) == 1
    a.flush_notices(now + 61)
    assert len(got) == 2
    a.watch_feed(1, True)
    answers["hook.example"] = 200
    a.flush_notices(now + 1e5)
    assert len(got) == 2 and not a.feed_down


def test_torn_logs_do_not_stop_the_start(tmp_path):
    from skywatch.fusion.feedback import FeedbackLog
    (tmp_path / "alerts.jsonl").write_text('{"ok": true, "anchor": "e1"}\n{"ok": tr')
    a, _ = _alerter(tmp_path, webhook="https://hook.example/in")
    assert a.sent == {"e1"}
    a.send_test()
    assert json.loads((tmp_path / "alerts.jsonl").read_text().splitlines()[-1])["test"] is True
    (tmp_path / "feedback.jsonl").write_text('{"verdict": "confirm", "anch')
    f = FeedbackLog(tmp_path / "feedback.jsonl")
    f.add({"verdict": "reject", "anchor": "e2"})
    assert [e["anchor"] for e in f.entries()] == ["e2"]
    FeedbackLog(tmp_path / "new.jsonl").add({"verdict": "reject"})
    assert (tmp_path / "new.jsonl").stat().st_mode & 0o777 == 0o600


# ---------------------------------------------------------------- backups
def test_backup_of_a_running_station_and_restore(live, tmp_path, tmp_path_factory):
    data = live.state.sky.data_dir
    live.state.security.audit.append(actor="a", method="POST", path="/x", status=200)
    elsewhere = tmp_path_factory.mktemp("adsb") / "elsewhere.sqlite"
    AdsbStore(elsewhere).add([{"icao24": "abc", "t": 1.0}])
    out = data / "backups"
    p = create(data, out, elsewhere)
    assert p.stat().st_mode & 0o777 == 0o600 and list(out.iterdir()) == [p]
    new = tmp_path / "new"
    assert restore(p, new) >= 4
    assert (new / "keys" / "dashboard_token").read_text() == (data / "keys" / "dashboard_token").read_text()
    assert sqlite3.connect(new / "adsb" / "elsewhere.sqlite").execute("SELECT icao24 FROM positions").fetchall() == [("abc",)]
    app = create_app(Session([Station("home", 52.05, 5.15)], [], [], {}, "live"), data_dir=new, brain_kind="scripted", auth=True)
    assert app.state.security.audit.verify()["ok"]
    with pytest.raises(FileExistsError):
        restore(p, new)


def test_backup_keep_and_no_adsb(live, tmp_path):
    data, out = live.state.sky.data_dir, tmp_path.parent / f"{tmp_path.name}-out"
    AdsbStore(data / "adsb.sqlite").add([{"icao24": "abc", "t": 1.0}])
    out.mkdir()
    for i in range(3):
        (out / f"skywatch-backup-2020010{i}-000000.tar.gz").write_bytes(b"")
    p = create(data, out, None, keep=2)
    assert sorted(x.name for x in out.iterdir()) == ["skywatch-backup-20200102-000000.tar.gz", p.name]
    restore(p, tmp_path / "r")
    assert (tmp_path / "r" / "cases.sqlite").exists() and not (tmp_path / "r" / "adsb.sqlite").exists()


# ---------------------------------------------------------------- release
def test_release_check(capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("release_check", ROOT / "scripts/release_check.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.main([]) == 0                                    # pyproject.toml and __init__.py agree
    assert m.main(["v99.0.0"]) == 1 and "99.0.0" in capsys.readouterr().err
    log = "# C\n## [Unreleased]\nx\n## [1.2.0] - 2026-01-01\n- a\n- b\n\n## [1.1.0]\nold\n"
    assert m.notes(log, "1.2.0") == "- a\n- b" and m.notes(log, "1.1.0") == "old" and m.notes(log, "1.3.0") == ""

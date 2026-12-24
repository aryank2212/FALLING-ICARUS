"""What an operator relies on: node health, verdicts that can be undone, and the read-only demo."""

import time

import pytest
from fastapi.testclient import TestClient

from skywatch.cli import main
from skywatch.dashboard.app import create_app
from skywatch.fusion.feedback import last_verdicts, suggest_unknown_threshold
from skywatch.fusion.matcher import FusionParams
from skywatch.ingest.replay import Session
from skywatch.models import Station
from skywatch.node_health import node_health
from skywatch.pipeline import run_fusion
from skywatch.sim.synthetic import generate
from skywatch.storage import Store


# ------------------------------------------------------------------ node health
@pytest.fixture(scope="module")
def session():
    w = generate(seed=7)
    out = run_fusion(w.stations, w.tracks, w.events, weather=w.context["weather"])
    return w, out, {r.event_id: r.status for r in out.results}


def _health(session, events, now, tracks=None):
    w, out, status = session
    return {h.node_id: h for h in node_health(out.stations, w.tracks if tracks is None else tracks, events, status, out.params, now)}


def test_working_nodes_are_never_called_silent(session):
    w, *_ = session
    for m in range(15, 61, 15):
        now = w.t0 + m * 60
        assert all(h.status == "ok" for h in _health(session, [e for e in w.events if e.t_obs <= now], now).values()), m


def test_a_node_that_stops_is_found_and_the_others_are_not_blamed(session):
    w, *_ = session
    events = [e for e in w.events if e.node_id != "node-B" or e.t_obs < w.t0 + 1800]
    h = _health(session, events, w.t0 + 3600)
    assert h["node-B"].status == "silent" and h["node-B"].missed_since >= 3 and "aircraft passed close enough" in h["node-B"].reason
    assert h["node-A"].status == h["node-C"].status == "ok"


def test_silence_without_aircraft_proves_nothing(session):
    w, *_ = session
    h = _health(session, [e for e in w.events if e.t_obs < w.t0 + 600], w.t0 + 3600, tracks=[])
    assert {x.status for x in h.values()} == {"quiet"}
    assert {x.status for x in _health(session, [], w.t0 + 3600).values()} == {"never"}


def test_node_health_endpoint_live_and_recorded(tmp_path):
    c = TestClient(create_app(generate(seed=7), data_dir=tmp_path / "a", brain_kind="scripted"))
    r = c.get("/api/nodes/health").json()
    assert not r["live"] and [n["status"] for n in r["nodes"]] == ["ok"] * 3
    live = TestClient(create_app(Session([Station("home", 52.0, 5.0)], [], [], {}, "live"), data_dir=tmp_path / "b", brain_kind="scripted"))
    assert live.get("/api/nodes/health").json()["nodes"][0]["status"] == "never"


# ------------------------------------------------------------------ verdicts
def test_reopen_undoes_a_verdict_everywhere(tmp_path):
    w = generate(seed=7, duration_s=900)
    c = TestClient(create_app(w, data_dir=tmp_path, brain_kind="scripted"))
    inc = c.get("/api/state").json()["incidents"][0]["incident_id"]
    assert c.post(f"/api/investigate/{inc}").status_code == 200

    def status(client):
        return next(i["status"] for i in client.get("/api/state").json()["incidents"] if i["incident_id"] == inc)

    def send(v):
        assert c.post("/api/feedback", json={"incident_id": inc, "verdict": v, "note": "n"}).status_code == 200
    send("reject")
    assert status(c) == "rejected" and c.get(f"/api/reports/{inc}").json()["analyst_verdict"] == "reject"
    send("reopen")
    assert status(c) == "open" and c.get(f"/api/reports/{inc}").json()["analyst_verdict"] is None
    assert status(TestClient(create_app(w, data_dir=tmp_path, brain_kind="scripted"))) == "open"   # after a restart too
    assert [e["verdict"] for e in c.get("/api/history/feedback").json()] == ["reject", "reopen"]   # nothing is erased


def test_only_the_standing_verdict_counts_for_the_suggestion():
    log = [{"anchor": "a", "verdict": "confirm", "p_unknown": .6}, {"anchor": "a", "verdict": "reject", "p_unknown": .6},
           {"anchor": "b", "verdict": "confirm", "p_unknown": .9}, {"anchor": "b", "verdict": "reopen"},
           {"anchor": "c", "verdict": "annotate"}]
    assert [(e["anchor"], e["verdict"]) for e in last_verdicts(log)] == [("a", "reject")]
    assert suggest_unknown_threshold(log, .5)["n_labels"] == 1


def test_verdict_on_an_incident_no_longer_in_memory_is_stored(tmp_path):
    from skywatch.fusion.anomaly import Incident
    old = Incident("INC-20260101-0001", ["n-1"], ["n"], 1.0, 2.0, "drone", .9, False, .8, 52.0, 5.0)
    s = Store(tmp_path / "cases.sqlite")
    s.upsert_incidents([old], live=True)
    s.close()
    c = TestClient(create_app(Session([Station("home", 52.0, 5.0)], [], [], {}, "live"), data_dir=tmp_path, brain_kind="scripted"))
    assert c.get("/api/state").json()["incidents"] == []
    assert c.post("/api/feedback", json={"incident_id": old.incident_id, "verdict": "confirm"}).status_code == 200
    assert c.get("/api/history/incidents").json()[0]["status"] == "confirmed"


# ------------------------------------------------------------------ read-only demo
@pytest.fixture
def demo(tmp_path):
    return TestClient(create_app(generate(seed=7), FusionParams(), tmp_path, "scripted", auth=False, read_only=True))


def test_read_only_refuses_every_route_that_is_not_listed(demo):
    from skywatch.dashboard.security import READ_ONLY_PATHS, READ_ONLY_POSTS, READ_ONLY_PREFIXES
    seen = 0
    for path, ops in demo.app.openapi()["paths"].items():
        for method in ops:
            url = path.replace("{", "").replace("}", "")
            allowed = url in READ_ONLY_POSTS if method != "get" else url in READ_ONLY_PATHS or url.startswith(READ_ONLY_PREFIXES)
            if not allowed:
                seen += 1
                assert demo.request(method.upper(), url).status_code == 403, (method, path)
    assert seen > 25
    for private in ("/api/audit", "/api/settings/keys", "/api/history/feedback", "/api/docs", "/node"):
        assert demo.get(private).status_code == 403, private
    assert demo.get("/static/../api/audit").status_code == 403


def test_read_only_preview_changes_nothing(demo, tmp_path):
    before = demo.get("/api/state").json()
    assert before["read_only"]
    r = demo.post("/api/fusion/rerun", json={"unknown_threshold": .95})
    assert r.json()["mode"] == "preview" and r.json()["counts"]["unknown"] < r.json()["current"]["unknown"]
    assert demo.post("/api/fusion/rerun", json={"temp_c": 30}).status_code == 403
    after = demo.get("/api/state").json()
    assert after["results"] == before["results"] and after["params"] == before["params"]
    assert not (tmp_path / "audit.jsonl").exists()   # no list of visitors
    served = demo.get("/api/ui/extensions").json()
    assert "/static/ext/90-demo.js" in served and not any("investigate" in x or "audit" in x for x in served)


def test_demo_command_uses_a_fresh_folder_and_investigates_everything(tmp_path, monkeypatch, capsys):
    import uvicorn
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SKYWATCH_BRAIN", "gemini")   # must not be used: a demo never spends API money on its own
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **k: apps.append((app, k)))
    assert main(["demo", "--read-only", "--host", "0.0.0.0"]) == 0
    assert "via scripted" in capsys.readouterr().out and not (tmp_path / "data").exists()
    c = TestClient(apps[0][0], base_url="http://localhost")
    assert all(i["has_report"] for i in c.get("/api/state").json()["incidents"])   # and no login for synthetic data


def test_a_real_recording_is_not_opened_to_the_network_by_accident(tmp_path, monkeypatch, capsys):
    import json

    import uvicorn
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "stations.json").write_text(json.dumps([{"node_id": "home", "lat": 52.0, "lon": 5.0}]))
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **k: apps.append(app))
    args = ["serve", "--read-only", "--session", str(tmp_path / "s"), "--host", "0.0.0.0"]
    assert main(args) == 0 and "shows where its sensor nodes are" in capsys.readouterr().out
    assert TestClient(apps[0], base_url="http://localhost").get("/api/state").status_code == 401
    with pytest.raises(SystemExit):
        main(["serve", "--read-only", "--live", "--lat", "1", "--lon", "1"])


def test_state_answer_is_quick_enough_for_a_poll(demo):
    t = time.perf_counter()
    assert demo.get("/api/state").status_code == 200
    assert time.perf_counter() - t < 2

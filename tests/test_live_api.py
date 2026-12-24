import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from skywatch.dashboard.app import create_app
from skywatch.ingest.node_protocol import sign
from skywatch.ingest.replay import Session
from skywatch.models import Station
from skywatch.sim.synthetic import generate

DRONE = {"drone": 0.95, "bird": 0.05}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("SKYWATCH_NODE_KEYS", "phone-9:k,phone-8:k8")
    monkeypatch.setenv("SKYWATCH_OFFLINE", "1")


def _live(tmp_path):
    return create_app(Session([Station("home", 52.05, 5.15)], [], [], {}, "live"), data_dir=tmp_path, brain_kind="scripted")


def _payload(seq, t=None, node="phone-9", key="k", probs=None):
    p = {"v": 1, "node_id": node, "seq": seq, "nonce": f"{node}-{seq}", "t": time.time() if t is None else t, "lat": 52.05,
         "lon": 5.15, "audio": {"duration_s": 6, "snr_db": 9, "class_probs": probs or DRONE}}
    p["sig"] = sign(p, key)
    return p


def _settle(app, by=200.0):
    while app.state.sky.engine.tick(time.time() + by):
        pass


def test_retry_after_a_lost_answer_is_not_a_second_event(tmp_path):
    app = _live(tmp_path)
    c = TestClient(app)
    p = _payload(1_765_000_000_123)
    a = c.post("/api/node/event", json=p).json()
    assert a["accepted"] and not a["final"] and a["status"] == "unknown" and a["event_id"] == "phone-9-1765000000123"
    b = c.post("/api/node/event", json=p)
    assert b.status_code == 200 and b.json()["duplicate"] and b.json()["event_id"] == a["event_id"]
    assert len(app.state.sky.world.events) == 1
    forged = {**p, "sig": "0" * 64}
    assert c.post("/api/node/event", json=forged).status_code == 403      # a retry must still be signed
    assert c.post("/api/node/event", json=[1]).status_code == 400
    # also across a restart
    app.state.sky.store.close()
    app2 = _live(tmp_path)
    r = TestClient(app2).post("/api/node/event", json=p)
    assert r.status_code == 200 and r.json()["duplicate"] and len(app2.state.sky.world.events) == 1


def test_event_is_only_acknowledged_once_stored(tmp_path, monkeypatch):
    app = _live(tmp_path)
    c = TestClient(app)
    st = app.state.sky
    real = st.store.add_event

    def full(*a, **k):
        raise sqlite3.OperationalError("database or disk is full")
    monkeypatch.setattr(st.store, "add_event", full)
    p = _payload(5)
    r = c.post("/api/node/event", json=p)
    assert r.status_code == 503 and r.headers["Retry-After"] and not st.world.events
    monkeypatch.setattr(st.store, "add_event", real)
    r = c.post("/api/node/event", json=p)                                  # same bytes: its nonce is already used up
    assert r.status_code == 200 and "duplicate" not in r.json() and len(st.store.events()) == 1 and not st.unstored


def test_incident_after_settling_keeps_its_id_verdict_and_report_over_a_restart(tmp_path):
    app = _live(tmp_path)
    c = TestClient(app)
    c.post("/api/node/event", json=_payload(1))
    s = c.get("/api/state").json()
    assert s["live"]["provisional"] == 1 and not s["incidents"] and s["results"][0]["final"] is False
    _settle(app)
    s = c.get("/api/state").json()
    inc = s["incidents"][0]
    assert s["results"][0]["final"] and inc["incident_id"].startswith("INC-20") and inc["incident_id"].endswith("-0001")
    assert c.post(f"/api/investigate/{inc['incident_id']}").json()["claims"]
    c.post("/api/feedback", json={"incident_id": inc["incident_id"], "verdict": "reject", "note": "neighbour's drone"})
    app.state.sky.store.close()

    app2 = _live(tmp_path)
    c2 = TestClient(app2)
    again = c2.get("/api/state").json()["incidents"][0]
    assert again["incident_id"] == inc["incident_id"] and again["status"] == "rejected" and again["has_report"]
    assert again["analyst_notes"] == ["neighbour's drone"]
    assert c2.get(f"/api/reports/{inc['incident_id']}/verify").json()["valid"]
    c2.post("/api/node/event", json=_payload(2, time.time() + 1, "phone-8", "k8", {"helicopter": 1.0}))
    _settle(app2)
    ids = {i["incident_id"] for i in c2.get("/api/state").json()["incidents"]}
    assert len(ids) == 2 and inc["incident_id"] in ids and max(ids).endswith("-0002")


def test_state_is_windowed_but_shows_every_incident(tmp_path):
    sc = generate(seed=7, duration_s=7200, n_adsb=40)
    app = create_app(Session(sc.stations, sc.tracks, sc.events, {}, "live"), data_dir=tmp_path, brain_kind="scripted")
    c = TestClient(app)
    s, full = c.get("/api/state?hours=0.5").json(), c.get("/api/state?hours=24").json()
    assert len(full["events"]) == len(sc.events) and len(s["events"]) < len(full["events"])
    assert len(s["incidents"]) == len(full["incidents"]) > 0
    known = {e["event_id"] for e in s["events"]}
    assert all(e in known for i in s["incidents"] for e in i["event_ids"])
    assert s["t_range"][1] - s["t_range"][0] == pytest.approx(1800)


def test_live_parameters_are_previewed_then_applied_forward_only(tmp_path):
    app = _live(tmp_path)
    c = TestClient(app)
    c.post("/api/node/event", json=_payload(1))
    _settle(app)
    r = c.post("/api/fusion/rerun", json={"noise_posterior": 0.001}).json()
    assert r["mode"] == "preview" and r["counts"]["noise"] == 1 and r["current"]["unknown"] == 1
    assert c.get("/api/state").json()["results"][0]["status"] == "unknown"
    r = c.post("/api/fusion/rerun", json={"noise_posterior": 0.001, "apply": True}).json()
    assert r["params_version"] == 1
    assert c.post("/api/fusion/rerun", json={"temp_c": "hot"}).status_code == 400
    assert c.get("/api/state").json()["results"][0]["status"] == "unknown"      # history stands
    app.state.sky.store.close()
    app2 = _live(tmp_path)
    c2 = TestClient(app2)
    assert c2.get("/api/state").json()["params"]["noise_posterior"] == 0.001
    assert c2.post("/api/node/event", json=_payload(2)).json()["status"] == "noise"


# ---------------------------------------------------------------------- investigation jobs

@pytest.fixture
def slow_agent(monkeypatch):
    import skywatch.agent.investigator as inv
    real, gate, runs = inv.investigate_incident, threading.Event(), []

    def slow(inc, *a, **k):
        runs.append(inc.incident_id)
        assert gate.wait(20)
        return real(inc, *a, **k)
    monkeypatch.setattr(inv, "investigate_incident", slow)
    yield gate, runs
    gate.set()


def _finished(c, job_id):
    for _ in range(200):
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["state"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_long_investigation_answers_at_once_and_runs_once(tmp_path, slow_agent):
    gate, runs = slow_agent
    c = TestClient(create_app(generate(seed=102, duration_s=1800), data_dir=tmp_path, brain_kind="scripted"))
    a, b = [i["incident_id"] for i in c.get("/api/state").json()["incidents"][:2]]
    r = c.post(f"/api/investigate/{a}?wait=0.2")
    assert r.status_code == 202 and r.json()["state"] == "running"
    assert c.post(f"/api/investigate/{a}?wait=0").json()["job_id"] == r.json()["job_id"]   # a second click joins the first
    q = c.post(f"/api/investigate/{b}?wait=0").json()
    assert q["state"] == "queued" and c.get("/api/live/status").json()["jobs"]["queued"] == 1
    assert c.get("/api/state").status_code == 200                          # the dashboard stays usable meanwhile
    gate.set()
    assert _finished(c, r.json()["job_id"])["state"] == "done" and _finished(c, q["job_id"])["state"] == "done"
    assert runs == [a, b] and c.get(f"/api/reports/{a}").json()["claims"]
    assert c.get("/api/jobs/999").status_code == 404


def test_failed_investigation_is_reported(tmp_path, monkeypatch):
    import skywatch.agent.investigator as inv

    def boom(*a, **k):
        raise TimeoutError("model did not answer")
    monkeypatch.setattr(inv, "investigate_incident", boom)
    c = TestClient(create_app(generate(seed=102, duration_s=1200), data_dir=tmp_path, brain_kind="scripted"))
    i = c.get("/api/state").json()["incidents"][0]["incident_id"]
    r = c.post(f"/api/investigate/{i}")
    assert r.status_code == 502 and "model did not answer" in r.json()["detail"]
    assert c.get("/api/jobs").json()["recent"][0]["state"] == "failed"


def test_live_jobs_resume_after_a_restart(tmp_path):
    app = _live(tmp_path)
    c = TestClient(app)
    c.post("/api/node/event", json=_payload(1))
    _settle(app)
    st = app.state.sky
    inc = st.out.incidents[0]
    job, _ = st.store.add_job(inc.event_ids[0], inc.incident_id, "analyst", True)
    st.store.claim_job(job)                                                # the server dies while the agent is running
    st.store.close()
    c2 = TestClient(_live(tmp_path))
    j = _finished(c2, job)
    assert j["state"] == "done" and j["attempts"] == 2
    assert c2.get(f"/api/reports/{inc.incident_id}").json()["claims"]


def test_auto_budget_survives_a_restart(tmp_path, monkeypatch):
    from skywatch.dashboard.autoinvest import AutoConfig, AutoInvestigator
    app = _live(tmp_path)
    st = app.state.sky
    for k in range(3):
        j, _ = st.store.add_job(f"a{k}", "INC-1", "auto", True)
        st.store.claim_job(j)
        st.store.finish_job(j)
    a = AutoInvestigator(st, "scripted", AutoConfig(enabled=True, per_hour=3), worker=False)
    assert a.status()["started_last_hour"] == 3 and a.status()["next_slot_in_s"] > 3500
    b = AutoInvestigator(st, "scripted", AutoConfig(enabled=True, per_hour=9, per_day=3), worker=False)
    assert b.status()["next_slot_in_s"] > 86_000


def test_undelivered_alert_is_sent_again(tmp_path):
    import httpx

    from skywatch.alerts import AlertConfig, Alerter
    from skywatch.fusion.anomaly import Incident
    up = [False]
    a = Alerter(AlertConfig(ntfy="https://10.0.0.5/t", allow_private=True), tmp_path / "alerts.jsonl",
                transport=httpx.MockTransport(lambda r: httpx.Response(200 if up[0] else 503)))
    inc = Incident("INC-1", ["e1"], ["n"], 0.0, 1.0, "drone", 0.9, False, 0.9, 52.0, 5.0)
    a.consider([inc], live=True, background=False)
    assert a.retry_failed(time.time() + 30) == 0                           # not yet
    assert a.retry_failed(time.time() + 61) == 1
    up[0] = True
    assert a.retry_failed(time.time() + 3601) == 1 and a.retry_failed(time.time() + 1e6) == 0
    assert [__import__("json").loads(x)["ok"] for x in (tmp_path / "alerts.jsonl").read_text().splitlines()] == [False, False, True]


def test_migrates_a_database_written_before_the_live_engine(tmp_path):
    from skywatch.storage import MIGRATIONS, SCHEMA_VERSION
    db = sqlite3.connect(tmp_path / "cases.sqlite")
    for _, stmts in MIGRATIONS[:2]:
        for q in stmts:
            db.execute(q)
    db.execute("PRAGMA user_version = 2")
    ev = '{"event_id": "phone-live-00001", "node_id": "phone", "t_obs": 2000.0, "class_probs": {"drone": 0.9}}'
    db.execute("INSERT INTO stations VALUES ('phone', '{\"node_id\": \"phone\", \"lat\": 52.0, \"lon\": 5.0}', 0)")
    db.execute("INSERT INTO events VALUES ('phone-live-00001', 'phone', 2000.0, ?, 0)", (ev,))
    db.commit()
    db.close()
    app = _live(tmp_path)
    assert app.state.sky.store.version == SCHEMA_VERSION
    _settle(app)
    assert [i.event_ids for i in app.state.sky.out.incidents] == [["phone-live-00001"]]

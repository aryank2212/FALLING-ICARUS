import time

import pytest
from fastapi.testclient import TestClient

from skywatch.dashboard.app import create_app
from skywatch.ingest.node_protocol import sign
from skywatch.sim.synthetic import generate


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYWATCH_NODE_KEYS", "phone-9:k")
    monkeypatch.setenv("SKYWATCH_OFFLINE", "1")
    app = create_app(generate(seed=102), data_dir=tmp_path, brain_kind="scripted")
    return TestClient(app)


def test_state_hides_truth(client):
    s = client.get("/api/state").json()
    assert s["synthetic"] and s["events"] and s["incidents"]
    assert all(e["truth"] is None for e in s["events"])


def test_replay_decision_only_is_fast(client):
    r = client.post("/api/fusion/rerun", json={"unknown_threshold": 0.9}).json()
    assert r["mode"] == "decision-only"
    r2 = client.post("/api/fusion/rerun", json={"unknown_threshold": 0.3}).json()
    assert r2["counts"]["unknown"] >= r["counts"]["unknown"]


def test_investigate_feedback_flow(client):
    inc = client.get("/api/state").json()["incidents"][0]["incident_id"]
    rep = client.post(f"/api/investigate/{inc}").json()
    assert rep["human_review_required"] and rep["claims"]
    assert client.get(f"/api/reports/{inc}?format=md").text.startswith("# Investigation report")
    fb = client.post("/api/feedback", json={"incident_id": inc, "verdict": "reject", "note": "wind gust"}).json()
    assert fb["verdict"] == "reject"
    s = client.get("/api/state").json()
    assert next(i for i in s["incidents"] if i["event_ids"][0] == fb["anchor"])["status"] == "rejected"
    assert client.get("/api/feedback/suggest").json()["suggestion"] is None  # too few labels: no suggestion
    assert client.post("/api/feedback", json={"incident_id": inc, "verdict": "delete_everything"}).status_code == 400


def test_node_event_endpoint(client):
    p = {"v": 1, "node_id": "phone-9", "seq": 1, "nonce": "x1", "t": time.time(), "lat": 52.05, "lon": 5.15,
         "audio": {"duration_s": 6, "snr_db": 9, "band_db": [-30, -32, -40, -45, -50, -55, -60, -65]}}
    p["sig"] = sign(p, "k")
    r = client.post("/api/node/event", json=p)
    assert r.status_code == 200 and r.json()["accepted"]
    assert client.post("/api/node/event", json=p).status_code == 403  # replay
    # live event survives a decision-only replay
    client.post("/api/fusion/rerun", json={"unknown_threshold": 0.55})
    assert any(e["node_id"] == "phone-9" for e in client.get("/api/state").json()["results"])

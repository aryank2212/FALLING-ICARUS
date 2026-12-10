import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from skywatch.cli import main
from skywatch.dashboard.app import create_app
from skywatch.ingest.replay import Session
from skywatch.models import AcousticEvent, Station
from skywatch.sim.synthetic import generate
from skywatch.storage import SCHEMA_VERSION, SchemaTooNew, Store


def test_migrations_upgrade_in_place_and_refuse_newer(tmp_path):
    p = tmp_path / "c.sqlite"
    db = sqlite3.connect(p)
    for s in __import__("skywatch.storage", fromlist=["MIGRATIONS"]).MIGRATIONS[0][1]:
        db.execute(s)
    db.execute("PRAGMA user_version = 1")
    db.commit()
    db.close()
    st = Store(p)                                   # v1 -> latest
    assert st.version == SCHEMA_VERSION
    assert {r[0] for r in st.db.execute("SELECT name FROM sqlite_master WHERE type='index'")} >= {"idx_events_t"}
    st.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    st.close()
    with pytest.raises(SchemaTooNew):
        Store(p)


def test_round_trips(tmp_path):
    st = Store(tmp_path / "c.sqlite")
    ev = AcousticEvent("n1-0001", "n1", 1000.0, {"jet": 0.9})
    st.add_event(ev, Station("n1", 52.0, 5.0))
    st.add_event(ev, Station("n1", 52.0, 5.0))      # idempotent
    assert [e.event_id for e in st.events()] == ["n1-0001"] and st.stations()[0].lat == 52.0
    st.put_report("a1", {"x": 1, "signed_at": "t1"}, "# r1")
    st.put_report("a1", {"x": 2, "signed_at": "t2"}, "# r2")
    assert st.report("a1") == {"x": 2, "signed_at": "t2"} and len(st.report_versions("a1")) == 2
    st.add_feedback({"anchor": "a1", "verdict": "confirm"})
    assert st.feedback("a1")[0]["verdict"] == "confirm"


def test_legacy_import_once(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "ev1.json").write_text(json.dumps({"signed_at": "x"}))
    (tmp_path / "reports" / "ev1.verdict.json").write_text("{}")
    (tmp_path / "feedback.jsonl").write_text(json.dumps({"anchor": "ev1", "verdict": "reject"}) + "\n")
    st = Store(tmp_path / "c.sqlite")
    assert st.import_legacy(tmp_path) == {"reports": 1, "feedback": 1}
    assert st.import_legacy(tmp_path) == {"reports": 0, "feedback": 0}


def test_dashboard_persists_incidents_reports_feedback(tmp_path):
    w = generate(seed=7, duration_s=900)
    c = TestClient(create_app(w, data_dir=tmp_path, brain_kind="scripted"))
    inc = c.get("/api/state").json()["incidents"][0]
    assert c.post(f"/api/investigate/{inc['incident_id']}").status_code == 200
    assert c.post("/api/feedback", json={"incident_id": inc["incident_id"], "verdict": "confirm"}).status_code == 200
    hist = c.get("/api/history/incidents?status=confirmed").json()
    assert [h["incident_id"] for h in hist] == [inc["incident_id"]]
    anchor = inc["event_ids"][0]
    assert len(c.get(f"/api/history/reports/{anchor}").json()) == 1
    assert c.get("/api/db/stats").json()["feedback"] == 1
    # a fresh app over the same data dir still has the history
    c2 = TestClient(create_app(w, data_dir=tmp_path, brain_kind="scripted"))
    assert c2.get("/api/history/incidents?status=confirmed").json()[0]["incident_id"] == inc["incident_id"]


def test_live_node_events_survive_restart(tmp_path, monkeypatch):
    st = Store(tmp_path / "cases.sqlite")
    st.add_event(AcousticEvent("phone-0001", "phone", 2000.0, {"drone": 0.8}), Station("phone", 52.1, 5.1))
    st.close()
    live = Session([Station("home", 52.0, 5.0)], [], [], {}, "live")
    app = create_app(live, data_dir=tmp_path, brain_kind="scripted")
    assert {e.event_id for e in app.state.sky.world.events} == {"phone-0001"}
    assert {s.node_id for s in app.state.sky.world.stations} == {"home", "phone"}
    # a replayed scenario never picks up live events
    app2 = create_app(generate(seed=1, duration_s=600), data_dir=tmp_path, brain_kind="scripted")
    assert "phone-0001" not in {e.event_id for e in app2.state.sky.world.events}


def test_cli_db(tmp_path, capsys):
    assert main(["db", "--data-dir", str(tmp_path), "--export-incidents", str(tmp_path / "i.json")]) == 0
    assert json.loads(capsys.readouterr().out.split("\n", 1)[1])["schema_version"] == SCHEMA_VERSION

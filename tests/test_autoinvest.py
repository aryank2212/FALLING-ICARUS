from skywatch.dashboard.autoinvest import AutoConfig, AutoInvestigator


def _app(tmp_path, monkeypatch, **env):
    from skywatch.dashboard.app import create_app
    from skywatch.ingest.replay import Session
    from skywatch.sim.synthetic import generate
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sc = generate(seed=7, duration_s=1800)
    live = Session(sc.stations, sc.tracks, sc.events, sc.context, "live")
    return create_app(live, data_dir=tmp_path, brain_kind="scripted")


def test_off_by_default_and_never_for_replays(tmp_path, monkeypatch):
    app = _app(tmp_path, monkeypatch)
    assert app.state.sky.auto.status()["queued"] == 0
    a = AutoInvestigator(app.state.sky, "scripted", AutoConfig(enabled=True, min_priority=0.0), worker=False)
    assert a.consider(app.state.sky.out.incidents, live=False) == []


def test_queue_priority_budget_and_reports(tmp_path, monkeypatch):
    app = _app(tmp_path, monkeypatch)
    st = app.state.sky
    a = AutoInvestigator(st, "scripted", AutoConfig(enabled=True, min_priority=0.0, per_hour=2, max_queue=3), worker=False)
    incs = st.out.incidents
    added = a.consider(incs, live=True)
    assert len(added) == min(3, len(incs)) and a.dropped == max(0, len(incs) - 3)
    assert a.consider(incs, live=True) == []                     # each incident once
    first = a.step()
    queued = [i for i in incs if i.incident_id in added]
    top = max(i.priority for i in queued)
    assert first and next(i for i in queued if i.incident_id == first["incident_id"]).priority == top   # highest first (ties ok)
    assert st.report_path(first["anchor"]).exists() and st.store.report(first["anchor"])
    assert a.step() is not None and a.step() is None             # budget: 2 per hour
    s = a.status()
    assert s["started_last_hour"] == 2 and s["queued"] == 1 and s["next_slot_in_s"] > 0


def test_env_enables_and_api_reports(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    app = _app(tmp_path, monkeypatch, SKYWATCH_AUTO_INVESTIGATE="1", SKYWATCH_AUTO_PER_HOUR="0",
               SKYWATCH_AUTO_MIN_PRIORITY="0")
    s = TestClient(app).get("/api/autoinvest").json()
    assert s["enabled"] and s["queued"] > 0 and s["started_last_hour"] == 0     # budget 0: queued, none run

import json

import pytest
from fastapi.testclient import TestClient

from skywatch.cli import main
from skywatch.dashboard.app import create_app
from skywatch.dashboard.security import AuditLog, RateLimiter
from skywatch.sim.synthetic import generate


@pytest.fixture(scope="module")
def world():
    return generate(seed=7, duration_s=900)


def _client(world, tmp_path, auth, monkeypatch=None):
    return TestClient(create_app(world, data_dir=tmp_path, brain_kind="scripted", auth=auth))


def test_open_on_loopback_but_audited(world, tmp_path):
    c = _client(world, tmp_path, auth=False)
    assert c.get("/api/state").status_code == 200
    assert c.post("/api/fusion/rerun", json={"unknown_threshold": 0.7}).status_code == 200
    e = c.get("/api/audit").json()
    assert e["verify"]["ok"] and e["entries"][-1]["path"] == "/api/fusion/rerun" and e["entries"][-1]["actor"] == "local"
    assert "unknown_threshold" not in json.dumps(e)          # bodies are never logged


def test_cross_origin_post_refused(world, tmp_path):
    c = _client(world, tmp_path, auth=False)
    r = c.post("/api/fusion/rerun", json={}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert c.post("/api/fusion/rerun", json={}, headers={"Origin": "http://testserver"}).status_code == 200


def test_auth_login_csrf_flow(world, tmp_path, monkeypatch):
    monkeypatch.setenv("SKYWATCH_DASHBOARD_TOKEN", "s3cret-token")
    c = _client(world, tmp_path, auth=True)
    assert c.get("/api/state").status_code == 401
    assert c.get("/", follow_redirects=False).headers["location"] == "/login"
    assert c.get("/login").status_code == 200 and c.get("/api/time").status_code == 200   # public
    assert c.post("/api/auth/login", json={"token": "nope", "analyst": "Ana"}).status_code == 401
    r = c.post("/api/auth/login", json={"token": "s3cret-token", "analyst": "Ana"})
    assert r.status_code == 200
    assert "httponly" in r.headers.get_list("set-cookie")[0].lower()
    assert c.get("/api/state").status_code == 200
    assert c.post("/api/fusion/rerun", json={}).status_code == 403                         # no CSRF header
    tok = c.cookies.get("sw_csrf")
    assert c.post("/api/fusion/rerun", json={}, headers={"X-CSRF-Token": tok}).status_code == 200
    log = c.get("/api/audit").json()
    actors = {(e["actor"], e["status"], e.get("detail")) for e in log["entries"]}
    assert ("Ana", 401, "wrong token") in actors and ("Ana", 200, "session started") in actors
    assert ("Ana", 403, "CSRF token missing or wrong") in actors
    assert c.post("/api/auth/logout", headers={"X-CSRF-Token": tok}).status_code == 200
    assert c.get("/api/state").status_code == 401


def test_node_events_stay_public_with_auth(world, tmp_path, monkeypatch):
    monkeypatch.setenv("SKYWATCH_DASHBOARD_TOKEN", "x")
    c = _client(world, tmp_path, auth=True)
    r = c.post("/api/node/event", json={"bad": "payload"})
    assert r.status_code not in (401, 403) or "rejected" in r.text   # reaches the node gateway, not the login wall


def test_token_file_created_0600(world, tmp_path, monkeypatch):
    monkeypatch.delenv("SKYWATCH_DASHBOARD_TOKEN", raising=False)
    _client(world, tmp_path, auth=True)
    p = tmp_path / "keys" / "dashboard_token"
    assert p.exists() and (p.stat().st_mode & 0o777) == 0o600 and len(p.read_text().strip()) >= 24


def test_login_rate_limited(world, tmp_path, monkeypatch):
    monkeypatch.setenv("SKYWATCH_DASHBOARD_TOKEN", "x")
    c = _client(world, tmp_path, auth=True)
    codes = [c.post("/api/auth/login", json={"token": "bad", "analyst": "m"}).status_code for _ in range(12)]
    assert 429 in codes and codes[0] == 401


def test_rate_limiter_refills():
    rl = RateLimiter(2, 60)
    assert rl.allow("a")[0] and rl.allow("a")[0]
    ok, wait = rl.allow("a")
    assert not ok and 0 < wait <= 30
    assert rl.allow("b")[0]


def test_audit_chain_detects_tampering(tmp_path, capsys):
    log = AuditLog(tmp_path / "audit.jsonl")
    for i in range(5):
        log.append(actor="a", method="POST", path=f"/x/{i}", status=200)
    assert log.verify() == {"ok": True, "entries": 5, "head": log.entries()[-1]["hash"]}
    assert AuditLog(tmp_path / "audit.jsonl").append(actor="b", path="/y")["seq"] == 6   # resumes the chain
    assert main(["audit", "--data-dir", str(tmp_path), "--verify"]) == 0
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    e = json.loads(lines[2])
    e["actor"] = "mallory"
    lines[2] = json.dumps(e)
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n")
    assert AuditLog(tmp_path / "audit.jsonl").verify()["broken_at"] == 3
    del lines[2]
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n")
    assert not AuditLog(tmp_path / "audit.jsonl").verify()["ok"]
    assert main(["audit", "--data-dir", str(tmp_path), "--verify"]) == 1
    assert "BROKEN" in capsys.readouterr().out

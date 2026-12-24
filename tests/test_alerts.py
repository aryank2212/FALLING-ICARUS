import json

import httpx
import pytest

from skywatch.alerts import AlertConfig, Alerter, format_alert
from skywatch.fusion.anomaly import Incident


def _inc(i, prio, status="open"):
    return Incident(f"INC-{i:04d}", [f"node-A-{i:04d}"], ["node-A", "node-B"], 1_765_000_000.0, 1_765_000_060.0,
                    "drone", 0.9, True, prio, 52.051234, 5.151234, status)


class Capture:
    def __init__(self, status=200):
        self.reqs, self.status = [], status

    def transport(self):
        return httpx.MockTransport(lambda r: (self.reqs.append(r), httpx.Response(self.status))[1])


@pytest.fixture
def cfg():
    return AlertConfig(ntfy="https://ntfy.sh/sw-test-topic", slack="https://hooks.slack.com/services/T/B/x",
                       min_priority=0.6, max_per_hour=3, allow_private=True)   # no DNS in tests


def test_message_is_review_only_and_location_free(cfg):
    m = format_alert(_inc(1, 0.9), cfg)
    assert "human review" in m["body"] and m["priority"] == "high"
    assert "52.05" not in m["body"] and "5.15" not in m["body"]
    m2 = format_alert(_inc(1, 0.9), AlertConfig(include_location=True, dashboard_url="https://sky.example/"))
    assert "52.05" in m2["body"] and m2["link"] == "https://sky.example/#incident=INC-0001"


def test_due_filters_dedups_and_caps(cfg, tmp_path):
    a = Alerter(cfg, tmp_path / "alerts.jsonl")
    incs = [_inc(1, 0.9), _inc(2, 0.5), _inc(3, 0.95, "rejected"), _inc(4, 0.7), _inc(5, 0.8), _inc(6, 0.99)]
    assert a.due(incs, live=False) == []                         # replays never alert by default
    assert [i.incident_id for i in a.due(incs, live=True)] == ["INC-0006", "INC-0001", "INC-0005"]   # cap 3/h
    assert a.due(incs, live=True) == []                          # already sent / capped


def test_send_posts_to_both_channels_and_logs_without_url(cfg, tmp_path):
    cap = Capture()
    a = Alerter(cfg, tmp_path / "alerts.jsonl", transport=cap.transport())
    r = a.send(_inc(1, 0.9))
    assert r["ok"] and set(r["channels"]) == {"ntfy", "slack"}
    by_host = {q.url.host: q for q in cap.reqs}
    assert by_host["ntfy.sh"].headers["Title"].startswith("SKYWATCH INC-0001")
    assert "human review" in json.loads(by_host["hooks.slack.com"].content)["text"]
    log = (tmp_path / "alerts.jsonl").read_text()
    assert "hooks.slack.com" not in log and "sw-test-topic" not in log     # webhook URLs are secrets
    # a restart remembers what was sent
    assert Alerter(cfg, tmp_path / "alerts.jsonl").due([_inc(1, 0.9)], live=True) == []


def test_refuses_http_and_private_targets(tmp_path):
    a = Alerter(AlertConfig(ntfy="http://ntfy.sh/x"), tmp_path / "a.jsonl", transport=Capture().transport())
    assert not a.send(_inc(1, 0.9))["ok"]
    b = Alerter(AlertConfig(slack="https://127.0.0.1/hook"), tmp_path / "b.jsonl", transport=Capture().transport())
    r = b.send(_inc(1, 0.9))
    assert not r["ok"] and "non-public" in r["channels"]["slack"]


def test_failure_is_reported_not_raised(cfg, tmp_path):
    a = Alerter(cfg, tmp_path / "alerts.jsonl", transport=Capture(status=500).transport())
    r = a.send(_inc(1, 0.9))
    assert not r["ok"] and r["channels"]["ntfy"] == "HTTP 500"


def test_from_env():
    c = AlertConfig.from_env({"SKYWATCH_ALERT_NTFY": "https://ntfy.sh/t", "SKYWATCH_ALERT_MIN_PRIORITY": "x"})
    assert c.channels == ["ntfy"] and c.min_priority == 0.6 and not c.replay


def test_api_status_and_test(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from skywatch.dashboard.app import create_app
    from skywatch.sim.synthetic import generate
    c = TestClient(create_app(generate(seed=7, duration_s=900), data_dir=tmp_path, brain_kind="scripted"))
    assert c.get("/api/alerts/status").json()["enabled"] is False
    assert c.post("/api/alerts/test").status_code == 400

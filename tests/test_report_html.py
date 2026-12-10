import json
import re

from fastapi.testclient import TestClient

from skywatch.agent.html_report import extract_signed, render_html
from skywatch.agent.integrity import verify_report
from skywatch.cli import main
from skywatch.dashboard.app import create_app
from skywatch.sim.synthetic import generate


def _signed(tmp_path):
    c = TestClient(create_app(generate(seed=7, duration_s=900), data_dir=tmp_path, brain_kind="scripted"))
    inc = c.get("/api/state").json()["incidents"][0]
    rep = c.post(f"/api/investigate/{inc['incident_id']}").json()
    return c, inc, rep


def test_api_export_is_standalone_and_verifiable(tmp_path):
    c, inc, rep = _signed(tmp_path)
    r = c.get(f"/api/reports/{inc['incident_id']}/export.html")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    h = r.text
    assert "Signature valid and evidence chain intact" in h and "Human review required" in h
    # self-contained: nothing fetched on open, no executable script
    assert not re.search(r"<(img|link|iframe)\b[^>]*\b(src|href)=\"https?:", h)
    assert not re.search(r"<script(?![^>]*application/json)", h)
    back = extract_signed(h)
    assert back == json.loads(json.dumps(rep)) and verify_report(back)["valid"]
    for sid in rep["sources"]:
        assert f'id="src-{sid}"' in h


def test_escaping_and_tamper_banner(tmp_path):
    _, _, rep = _signed(tmp_path)
    evil = json.loads(json.dumps(rep))
    evil["summary"] = '<img src=x onerror=alert(1)></script><script>alert(2)</script>'
    h = render_html(evil, verify_report(evil), verdict="<b>confirm</b>")
    visible = h.split('<script type="application/json" id="signed-report">')[0]
    assert "<img src=x" not in visible and "<script>alert" not in visible and "&lt;b&gt;confirm" in h
    # inside the inert JSON block nothing can close the element early
    assert "</script><script>" not in h
    assert "Did NOT verify" in h
    assert extract_signed(h)["summary"] == evil["summary"]    # embedded copy survives the escaping


def test_cli(tmp_path, capsys):
    _, _, rep = _signed(tmp_path)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(rep))
    assert main(["report-html", str(p), "--verdict", "confirm"]) == 0
    assert "signature valid" in capsys.readouterr().out
    assert "Analyst verdict" in (tmp_path / "r.html").read_text()

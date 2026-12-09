import copy
import json
import os
import stat

import pytest
from fastapi.testclient import TestClient

from skywatch.agent.brain import ScriptedBrain
from skywatch.agent.integrity import load_or_create_key, public_b64, sign_report, verify_chain, verify_report
from skywatch.agent.investigator import investigate_incident
from skywatch.agent.memory import ClaimGraph
from skywatch.pipeline import run_fusion


def _graph():
    g = ClaimGraph()
    for i in range(3):
        g.add_source(f"tool{i}", {"i": i}, {"value": i, "nested": [i, {"x": i}]}, "A")
    return g


def test_chain_detects_edit_removal_and_reorder():
    g = _graph()
    srcs = {k: v.to_dict() for k, v in g.sources.items()}
    assert verify_chain(srcs, g.head)["valid"]
    edited = copy.deepcopy(srcs)
    edited["S2"]["data"]["value"] = 999
    r = verify_chain(edited, g.head)
    assert not r["valid"] and r["broken_at"] == "S2" and "altered" in r["reason"]
    removed = {k: v for k, v in srcs.items() if k != "S3"}
    assert "head" in verify_chain(removed, g.head)["reason"]
    reordered = {k: srcs[k] for k in ("S2", "S1", "S3")}
    assert not verify_chain(reordered, g.head)["valid"]
    assert verify_chain(json.loads(json.dumps(srcs)), g.head)["valid"]  # survives a JSON round trip


@pytest.fixture(scope="module")
def report(scenario):
    out = run_fusion(scenario.stations, scenario.tracks, scenario.events)
    return investigate_incident(out.incidents[0], out, scenario, brain=ScriptedBrain(), offline=True)


def test_sign_and_verify(report, tmp_path):
    key = load_or_create_key(tmp_path / "k.pem")
    signed = json.loads(json.dumps(sign_report(report.to_dict(), key), default=str))  # as stored on disk
    pub = public_b64(key.public_key())
    r = verify_report(signed, [pub])
    assert r["valid"] and r["signature_valid"] and r["trusted"] and r["chain"]["valid"]
    assert r["chain"]["length"] == len(signed["sources"]) and signed["evidence_chain_head"] == r["chain"]["head"]

    tampered = copy.deepcopy(signed)
    tampered["summary"] = "Nothing to see here."
    assert not verify_report(tampered, [pub])["signature_valid"]

    evidence = copy.deepcopy(signed)
    first = next(iter(evidence["sources"]))
    evidence["sources"][first]["data"] = {"forged": True}
    r = verify_report(evidence, [pub])
    assert not r["valid"] and not r["chain"]["valid"]

    unsigned = {k: v for k, v in signed.items() if k != "signature"}
    assert verify_report(unsigned)["valid"] is False and "not signed" in verify_report(unsigned)["reason"]

    attacker = load_or_create_key(tmp_path / "attacker.pem")
    resigned = sign_report(tampered, attacker)  # a forger re-signs with their own key
    r = verify_report(resigned, [pub])
    assert r["signature_valid"] and not r["trusted"]  # valid signature, but not by a key we trust


def test_key_file_private_and_stable(tmp_path):
    p = tmp_path / "keys" / "k.pem"
    k1 = load_or_create_key(p)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert public_b64(load_or_create_key(p).public_key()) == public_b64(k1.public_key())


def test_dashboard_signs_and_keeps_verdict_outside(tmp_path):
    from skywatch.dashboard.app import create_app
    from skywatch.sim.synthetic import generate
    c = TestClient(create_app(generate(seed=105), data_dir=tmp_path, brain_kind="scripted"))
    inc = c.get("/api/state").json()["incidents"][0]["incident_id"]
    rep = c.post(f"/api/investigate/{inc}").json()
    assert rep["signature"]["alg"] == "Ed25519"
    v = c.get(f"/api/reports/{inc}/verify").json()
    assert v["valid"] and v["trusted"] and v["key_id"] == v["this_installation_key"]
    c.post("/api/feedback", json={"incident_id": inc, "verdict": "reject", "note": "wind"})
    assert c.get(f"/api/reports/{inc}").json()["analyst_verdict"] == "reject"
    assert c.get(f"/api/reports/{inc}/verify").json()["valid"]  # the verdict did not touch the signed report
    assert "Signed" in c.get(f"/api/reports/{inc}?format=md").text
    c.post(f"/api/investigate/{inc}")  # a fresh report starts without the old verdict
    assert c.get(f"/api/reports/{inc}").json()["analyst_verdict"] is None


def test_cli_verify_report_exit_codes(report, tmp_path, capsys):
    from skywatch.cli import main
    key = load_or_create_key(tmp_path / "k.pem")
    good = tmp_path / "good.json"
    good.write_text(json.dumps(sign_report(report.to_dict(), key), default=str))
    assert main(["verify-report", str(good), "--trust", public_b64(key.public_key())]) == 0
    bad = json.loads(good.read_text())
    bad["confidence"] = 0.99
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    assert main(["verify-report", str(tmp_path / "bad.json")]) == 2

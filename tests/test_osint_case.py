import base64
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from test_osint_metadata import crafted_jpeg

from skywatch.agent import brain as brain_mod
from skywatch.agent.brain import BrainTurn, ClaudeBrain, ToolCall, parse_text_tool_call
from skywatch.agent.case_agent import Coach, investigate_case
from skywatch.agent.integrity import load_or_create_key, verify_report
from skywatch.osint.case import CaseInput, classify_text, run_case


def test_classify_text():
    c = classify_text("see https://x.com/a/status/1585341984679469056, example.org and 8.8.8.8; mail me at a@b.de. photo.jpg")
    assert c["urls"] == ["https://x.com/a/status/1585341984679469056"] and c["ips"] == ["8.8.8.8"]
    assert "example.org" in c["domains"] and "b.de" not in c["domains"] and "photo.jpg" not in c["domains"]


@pytest.fixture
def photo(tmp_path):
    return crafted_jpeg(tmp_path / "in.jpg")


def test_public_scene_uses_gps_and_signs_the_case(tmp_path, photo):
    key = load_or_create_key(tmp_path / "k.pem")
    rep = run_case(CaseInput(text="caption from Berlin", files=[(photo, "IMG_20240512_103000.jpg")], scene="public", online=False),
                   tmp_path / "cases", signing_key=key)
    d = rep.to_dict()
    assert d["scene"]["location_tools"] == "unlocked"
    top = d["location"]["candidates"][0]
    assert top["kind"] == "gps" and abs(top["lat"] - 52.514) < 0.01
    assert d["media"][0]["metadata"]["gps"]["lat"] and d["media"][0]["analysis_file"].endswith("_analysis.jpg")
    assert d["location"]["country_priors"][0]["country"] == "DE"            # IPTC country code + UTC offset
    assert d["sources"] and d["evidence_chain_head"]
    saved = json.loads((tmp_path / "cases" / rep.case_id / "case.json").read_text())
    v = verify_report(saved)
    assert v["signature_valid"] and v["chain"]["valid"]


def test_undeclared_scene_withholds_gps_and_locks_location(tmp_path, photo):
    d = run_case(CaseInput(files=[(photo, "a.jpg")], scene="unsure", online=False), tmp_path / "cases").to_dict()
    assert d["scene"]["location_tools"] == "locked"
    assert d["media"][0]["metadata"]["gps"] == {"present": True, "withheld": "GPS is used only when the scene is declared public"}
    assert not d["location"]["candidates"] and d["location"]["country_priors"]
    assert "52.51" not in json.dumps(d["location"])


def test_private_scene_is_a_privacy_audit(tmp_path, photo):
    d = run_case(CaseInput(files=[(photo, "a.jpg")], scene="private", online=False), tmp_path / "cases").to_dict()
    assert d["scene"]["location_tools"] == "locked" and d["privacy_audit"]
    assert any("GPS" in x for x in d["privacy_audit"])


def test_scripted_agent_reports_from_the_evidence(tmp_path, photo):
    rep = run_case(CaseInput(files=[(photo, "a.jpg")], scene="public", online=False), tmp_path / "cases")
    r = investigate_case(rep.to_dict(), tmp_path / "cases" / rep.case_id, brain=brain_mod.ScriptedBrain(), online=False).to_dict()
    assert r["brain"] == "scripted-case" and r["location"] and abs(r["location"]["lat"] - 52.514) < 0.01
    assert r["human_review_required"] and not r["rejected_uncited"]
    locked = run_case(CaseInput(files=[(photo, "a.jpg")], scene="private", online=False), tmp_path / "cases")
    r2 = investigate_case(locked.to_dict(), tmp_path / "cases" / locked.case_id, brain=brain_mod.ScriptedBrain(), online=False).to_dict()
    assert r2["location"] is None


class Recorder(brain_mod.Brain):
    name = "rec"

    def __init__(self):
        self.seen = []

    def next(self, system, history, tools):
        self.seen.append(([m.get("text") for m in history if m["role"] == "user"], [t["name"] for t in tools]))
        return BrainTurn(None, [ToolCall("x", "geocode", {"query": "q"})])


def test_coach_warns_on_repeated_failures_and_forces_the_report_at_the_end():
    inner = Recorder()
    c = Coach(inner, max_steps=6, submit_name="submit_case_report")
    tools = [{"name": "geocode"}, {"name": "submit_case_report"}]
    hist = [{"role": "user", "text": "go"}]
    for i in range(5):
        hist += [{"role": "assistant", "text": None, "tool_calls": [ToolCall(f"c{i}", "geocode", {"query": "q"})]},
                 {"role": "tool", "call_id": f"c{i}", "name": "geocode", "content": {"error": "LookupError: down"}}]
        c.next("sys", hist, tools)
    notes = " ".join(t for users, _ in inner.seen for t in users if t and t.startswith("COACH"))
    assert "geocode failed" in notes and "exact arguments" in notes and "step(s) left" in notes
    assert inner.seen[-1][1] == ["submit_case_report"]          # last steps: only the report tool is offered


def test_claude_brain_converts_history_and_parses_tool_use(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    sent = {}

    def handler(req):
        sent.update(json.loads(req.content))
        assert req.headers["anthropic-version"] == "2023-06-01" and req.headers["x-api-key"] == "test-key"
        return httpx.Response(200, json={"model": "claude-opus-5-5", "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5},
                                         "content": [{"type": "text", "text": "Checking."},
                                                     {"type": "tool_use", "id": "toolu_1", "name": "geocode", "input": {"query": "Berlin"}}]})
    b = ClaudeBrain()
    b.client = httpx.Client(transport=httpx.MockTransport(handler))
    img = {"label": "M1", "mime": "image/jpeg", "b64": base64.b64encode(b"x").decode()}
    hist = [{"role": "user", "text": "start", "images": [img]},
            {"role": "assistant", "text": None, "tool_calls": [ToolCall("toolu_0", "view_image", {"media_id": "M1"})]},
            {"role": "tool", "call_id": "toolu_0", "name": "view_image", "content": {"ok": 1}, "images": [img]},
            {"role": "user", "text": "COACH: hurry"}]
    t = b.next("sys", hist, [{"name": "geocode", "description": "d", "parameters": {"type": "object", "properties": {}}}])
    assert t.tool_calls[0].id == "toolu_1" and t.tool_calls[0].args == {"query": "Berlin"} and b.name == "claude:claude-opus-5-5"
    msgs = sent["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]       # tool result + coach note share one user turn
    assert msgs[2]["content"][0]["type"] == "tool_result" and msgs[2]["content"][-1]["text"] == "COACH: hurry"
    assert any(blk.get("type") == "image" for blk in msgs[0]["content"]) and sent["tools"][0]["input_schema"]["type"] == "object"


def test_text_tool_protocol_parsing():
    c = parse_text_tool_call('Sure:\n```json\n{"tool": "geocode", "arguments": {"query": "Wilhelm {x}"}}\n```', {"geocode"})
    assert c and c.name == "geocode" and c.args == {"query": "Wilhelm {x}"}
    assert parse_text_tool_call('{"tool": "rm_rf", "arguments": {}}', {"geocode"}) is None
    assert parse_text_tool_call("no json here", {"geocode"}) is None


def test_ollama_text_protocol_for_models_without_tools(monkeypatch):
    monkeypatch.setattr(brain_mod, "ollama_models", lambda host=None, timeout=3.0: [
        {"name": "moondream:latest", "vision": True, "tools": False, "caps": {"vision"}, "params": "1B", "size_gb": 1.7}])
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    b = brain_mod.OllamaBrain()
    assert b.model == "moondream:latest" and not b.native_tools
    sent = {}

    def handler(req):
        sent.update(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": 'I will call {"tool": "geocode", "arguments": {"query": "Berlin"}}'}})
    b.client = httpx.Client(transport=httpx.MockTransport(handler))
    t = b.next("sys", [{"role": "user", "text": "go"}], [{"name": "geocode", "description": "d", "parameters": {}}])
    assert t.tool_calls[0].name == "geocode" and "tools" not in sent and "TOOLS." in sent["messages"][0]["content"]
    assert sent["options"]["num_ctx"] >= 8192


def test_api_case_agent_and_file_rules(tmp_path, photo):
    from skywatch.dashboard.app import create_app
    from skywatch.sim.synthetic import generate
    client = TestClient(create_app(generate(seed=104), data_dir=tmp_path, brain_kind="scripted"))
    b64 = base64.b64encode(photo.read_bytes()).decode()
    assert client.post("/api/osint/case", json={"text": ""}).status_code == 400
    assert client.post("/api/osint/case", json={"text": "x", "scene": "bogus"}).status_code == 400
    assert client.post("/api/osint/case", json={"files": [{"name": "a.txt", "b64": base64.b64encode(b"hello").decode()}]}).status_code == 415
    r = client.post("/api/osint/case", json={"text": "test", "scene": "public", "online": False, "files": [{"name": "IMG_1.jpg", "b64": b64}]})
    assert r.status_code == 200, r.text
    d = r.json()
    cid = d["case_id"]
    assert client.get(f"/api/osint/case/{cid}/file/{d['media'][0]['analysis_file']}").status_code == 200
    assert client.get(f"/api/osint/case/{cid}/file/case.json").status_code == 404           # only analysis artifacts are served
    assert client.get(f"/api/osint/case/{cid}/file/..%2F..%2Fsecret").status_code in (400, 404)
    assert client.get("/api/osint/case/CASE-0000000000").status_code == 404
    rep = client.post(f"/api/osint/case/{cid}/agent", json={"brain": "scripted"}).json()
    assert rep["brain"] == "scripted-case" and rep["location"]
    assert client.get(f"/api/osint/case/{cid}").json()["agent_report"]["brain"] == "scripted-case"
    assert client.get("/api/osint/cases").json()[0]["case_id"] == cid
    assert client.post(f"/api/osint/case/{cid}/agent", json={"brain": "hal9000"}).status_code == 400
    sb = client.post("/api/osint/sunband", json={"utc": "2024-06-21T09:00:00Z", "elevation_deg": 35}).json()
    assert sb["outer"] and abs(sb["check_elevation_deg"] - 35) < 0.3
    assert "brains" in client.get("/api/osint/brains").json()


class _BrandGaz:
    """A gazetteer that only ever matches a brand/company feature, wherever it is asked."""
    dropped_dwellings = 0

    def search(self, q, cc=None, limit=6):
        from skywatch.osint.geo import Place
        return [Place("Dassault Systèmes", 48.7871, 2.2112, "office=company", "FR", "Vélizy, France", 0.4, None, q)]

    def reverse_area(self, lat, lon):
        return {}


def test_brand_only_photo_is_undetermined_not_a_confident_guess(tmp_path):
    import io

    from PIL import Image
    plain = tmp_path / "poster.jpg"              # no EXIF, no GPS: the only lead is the brand word
    buf = io.BytesIO()
    Image.new("RGB", (240, 180), (90, 90, 90)).save(buf, "JPEG")
    plain.write_bytes(buf.getvalue())
    # the only lead is a company/brand name (passed as text so no vision model is needed) -> no confident location
    rep = run_case(CaseInput(text="Dassault Rafale", files=[(plain, "poster.jpg")], scene="public"),
                   tmp_path / "cases", gazetteer=_BrandGaz(), overpass=None)
    d = rep.to_dict()
    assert d["location"]["determined"] is False
    assert any("undetermined" in n.lower() for n in d["location"]["notes"])
    assert any(c["kind"] == "brand" for c in d["location"]["candidates"])
    # the scripted agent must say undetermined and pin no location
    r = investigate_case(d, tmp_path / "cases" / rep.case_id, brain=brain_mod.ScriptedBrain(),
                         online=False, fetcher=None).to_dict()
    assert r["location"] is None and "undetermined" in r["classification"].lower()


def test_settings_keys_endpoint(tmp_path, monkeypatch):
    import os

    from skywatch.dashboard.app import create_app
    from skywatch.sim.synthetic import generate
    envf = tmp_path / ".env"
    monkeypatch.setenv("SKYWATCH_ENV_FILE", str(envf))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = TestClient(create_app(generate(seed=104), data_dir=tmp_path, brain_kind="scripted"))
    g = client.get("/api/settings/keys").json()
    assert any(s["name"] == "ANTHROPIC_API_KEY" and s["set"] is False for s in g["settings"]) and "brains" in g
    r = client.post("/api/settings/keys", json={"ANTHROPIC_API_KEY": "sk-ant-abcd1234secret", "GEMINI_MODEL": "gemini-z"})
    assert r.status_code == 200
    body = r.json()
    assert body["persisted"] and "sk-ant-abcd1234secret" not in json.dumps(body)       # secret never echoed
    a = next(s for s in body["settings"] if s["name"] == "ANTHROPIC_API_KEY")
    assert a["set"] and a["hint"].endswith("cret") and os.environ["ANTHROPIC_API_KEY"] == "sk-ant-abcd1234secret"
    assert "ANTHROPIC_API_KEY=sk-ant-abcd1234secret" in envf.read_text() and (envf.stat().st_mode & 0o77) == 0  # 0600
    assert client.post("/api/settings/keys", json={"PATH": "/evil"}).status_code == 400   # allowlist
    assert client.post("/api/settings/keys", json={"ANTHROPIC_API_KEY": "with\nnewline"}).status_code == 400
    client.post("/api/settings/keys", json={"ANTHROPIC_API_KEY": ""})                      # unset
    assert not next(s for s in client.get("/api/settings/keys").json()["settings"] if s["name"] == "ANTHROPIC_API_KEY")["set"]
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

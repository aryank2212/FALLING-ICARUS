import json
from pathlib import Path

import pytest

from skywatch.agent import transcript as tr
from skywatch.agent.brain import ScriptedBrain
from skywatch.agent.investigator import investigate_incident, replay_investigation
from skywatch.pipeline import run_fusion

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "transcripts").glob("*.json"))


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_recorded_cases_still_give_the_same_report(path, monkeypatch):
    import httpx
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **k: pytest.fail("replay must not use the network"))
    doc = tr.load(path)
    assert tr.diff(doc["expected"], tr.stable_view(replay_investigation(doc).to_dict())) == []


def test_recordings_do_not_contain_ground_truth():
    assert len(FIXTURES) >= 3
    for p in FIXTURES:
        assert "unknown:" not in p.read_text() and '"truth"' not in p.read_text()


def test_model_style_case_shows_a_bounced_citation_and_one_source_per_fact():
    doc = tr.load(next(p for p in FIXTURES if p.stem == "model-style"))
    assert len(doc["turns"]) == 5                               # the first submission was sent back
    adsb = [s for s in doc["expected"]["sources"].values() if s["tool"] == "adsb_history"]
    assert len(adsb) == 1                                       # asked twice, once with the default spelled out


def test_record_replay_round_trip_and_drift(scenario, tmp_path):
    out = run_fusion(scenario.stations, scenario.tracks, scenario.events)
    f = tmp_path / "case.json"
    rep = investigate_incident(out.incidents[0], out, scenario, brain=ScriptedBrain(), offline=True, record=f)
    doc = tr.load(f)
    again = replay_investigation(doc)
    assert tr.stable_view(again.to_dict()) == tr.stable_view(rep.to_dict())
    changed = json.loads(json.dumps(doc))
    changed["turns"][-1]["calls"][0]["args"]["confidence"] = 0.01
    assert any("confidence" in d for d in tr.diff(doc["expected"], tr.stable_view(replay_investigation(changed).to_dict())))
    missing = {**doc, "tools": {}}
    r = replay_investigation(missing)
    assert len(r.sources) == 1                                  # nothing is invented for a call that was not recorded


def test_brain_failure_is_recorded_and_replayed(scenario, tmp_path):
    class Down(ScriptedBrain):
        def next(self, system, history, tools):
            raise TimeoutError("model offline")
    out = run_fusion(scenario.stations, scenario.tracks, scenario.events)
    rep = investigate_incident(out.incidents[0], out, scenario, brain=Down(), offline=True, record=tmp_path / "x.json")
    again = replay_investigation(tr.load(tmp_path / "x.json"))
    assert rep.classification == again.classification == "unresolved"


def test_unknown_format_is_refused(tmp_path):
    (tmp_path / "x.json").write_text('{"format": 99}')
    with pytest.raises(ValueError, match="format"):
        tr.load(tmp_path / "x.json")

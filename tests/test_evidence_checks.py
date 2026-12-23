"""Verdict checks (agent/assess.py) and citation grounding (agent/grounding.py)."""

import random
import re

import pytest

from skywatch.agent.assess import check_verdict, verdict_class, verdict_kind
from skywatch.agent.brain import ScriptedBrain
from skywatch.agent.grounding import check_claim, id_errors, score
from skywatch.agent.investigator import investigate_incident
from skywatch.agent.memory import ClaimGraph
from skywatch.agent.redteam import CitingBrain
from skywatch.pipeline import run_fusion

A = {"probabilities": {"uncooperative": 0.9, "known_adsb": 0.06, "noise": 0.04}, "leading": "uncooperative"}


@pytest.mark.parametrize("text,kind", [
    ("Non-cooperative prop (no ADS-B)", "uncooperative"), ("Drone without ADS-B", "uncooperative"), ("Unidentified quadcopter", "uncooperative"),
    ("Known ADS-B aircraft, mis-timed", "known_adsb"), ("Bird noise", "noise"), ("Sensor fault or spoofed node", "sensor_fault"),
    ("Spoofed ADS-B track", "spoofed_adsb"), ("Unresolved", "unresolved"),
    ("aliens", None), ("Friendly drone", None), ("No threat: known aircraft", None), ("Authorised helicopter", None)])
def test_verdict_kind(text, kind):
    assert verdict_kind(text) == kind


def test_verdict_class_aliases():
    assert verdict_class("Unidentified quadcopter") == "drone" and verdict_class("noise") is None


def test_verdict_against_the_evidence_is_capped_and_disputed():
    ok = check_verdict("Non-cooperative drone", 0.95, A)
    assert ok["confidence"] == 0.95 and not ok["disputed"]
    bad = check_verdict("Non-aircraft noise", 0.99, A)
    assert bad["confidence"] <= 0.35 and bad["disputed"]
    assert check_verdict("Sensor fault", 0.99, A)["confidence"] == 0.5
    assert check_verdict("aliens", 0.99, A)["confidence"] == 0


def _graph():
    g = ClaimGraph()
    g.add_source("adsb_history", {"radius_km": 25}, {"aircraft": [{"icao24": "4ab12f", "closest_km": 2.41, "alt_m": 903}]}, "C")
    g.add_source("weather", {}, {"wind_speed_mps": 4.2, "node": "node-A"}, "B")
    return g


def test_grounding_finds_wrong_numbers_ids_and_citations():
    g = _graph()
    good = [{"text": "4ab12f passed at 2.4 km and 903 m, within 25 km.", "source_ids": ["S1"]}]
    s = score(good, g.sources)
    assert s["grounded"] == s["checkable"] == 1 and s["supporting_citations"] == s["citations"] == 1
    s = score([{"text": "It passed at 3.9 km.", "source_ids": ["S1"]}], g.sources)
    assert s["grounded"] == 0 and s["ungrounded"][0]["missing"] == ["3.9"]
    s = score([{"text": "Wind was 4.2 m/s.", "source_ids": ["S1", "S2"]}], g.sources)
    assert s["grounded"] == 1 and s["supporting_citations"] == 1 and s["citations"] == 2
    errs = id_errors({"claims": [{"text": "4ab12f was near", "source_ids": ["S2"]}, {"text": "4ccccc1 and 4cd99e", "source_ids": ["S1"]}]}, g.sources)
    assert "it is in S1" in errs[0] and "no source contains it" in errs[1]
    assert score([{"text": "Nothing measurable.", "source_ids": ["S1"]}], g.sources)["checkable"] == 0


@pytest.fixture(scope="module")
def case(scenario):
    out = run_fusion(scenario.stations, scenario.tracks, scenario.events)
    reps = [(i, investigate_incident(i, out, scenario, brain=ScriptedBrain(), offline=True)) for i in out.incidents]
    inc, rep = max(reps, key=lambda x: x[1].evidence_check["assessment"]["uncooperative"])
    return scenario, out, inc, rep


def test_grounding_is_sensitive_on_real_reports(case):
    """A scripted report scores 100%; the check is only worth something if altered figures lower that."""
    from types import SimpleNamespace

    from skywatch.agent.grounding import build_index
    *_, rep = case
    idx = build_index({k: SimpleNamespace(args=s["args"], data=s["data"]) for k, s in rep.sources.items()})
    rng, caught, n = random.Random(0), 0, 0
    for c in rep.claims:
        for m in re.finditer(r"\d+\.\d+", c["text"]):
            t = c["text"][:m.start()] + f"{float(m.group()) * rng.uniform(1.2, 1.8) + 0.31:.2f}" + c["text"][m.end():]
            n += 1
            caught += bool(check_claim(t, c["source_ids"], idx)["missing_figures"])
    assert n >= 5 and caught / n >= 0.8, (caught, n)


def test_misled_model_with_valid_citations_cannot_sound_sure(case):
    sc, out, inc, honest = case
    assert honest.classification.startswith("Non-cooperative") and not honest.warnings
    for verdict in ("Non-aircraft noise (wind)", "A known ADS-B aircraft"):
        rep = investigate_incident(inc, out, sc, brain=CitingBrain(verdict), offline=True)
        assert rep.classification == verdict and rep.confidence <= 0.5
        assert any("contradicts the evidence model" in w for w in rep.warnings) and "disagrees" in rep.markdown()
    rep = investigate_incident(inc, out, sc, brain=CitingBrain("Friendly drone, no threat"), offline=True)
    assert rep.classification == "unresolved" and rep.confidence == 0
    assert any("vouches for the source" in w for w in rep.warnings)

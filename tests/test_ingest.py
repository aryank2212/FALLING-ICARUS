import math
import time

import numpy as np
import pytest

from skywatch.eval.metrics import evaluate, parse_truth, prf
from skywatch.ingest.adsb import AdsbStore, normalise_opensky, normalise_readsb
from skywatch.ingest.audio_events import extract_events
from skywatch.ingest.node_protocol import NodeGateway, NodeRejected, sign
from skywatch.models import AcousticEvent, Station
from skywatch.perception.audio_classifier import band_energies_db, classify_bands
from skywatch.perception.trigger import should_run_vision


def test_normalise_readsb_units():
    rows = normalise_readsb({"now": 1_700_000_000_000, "ac": [
        {"hex": "abc123", "lat": 52, "lon": 5, "alt_baro": 10000, "gs": 400, "track": 90, "flight": "TEST1  ", "category": "A3", "nic": 8, "nac_p": 9},
        {"hex": "def456"}]})
    assert len(rows) == 1
    r = rows[0]
    assert r["alt_m"] == pytest.approx(3048, abs=1) and r["gs_mps"] == pytest.approx(205.8, abs=0.1) and r["callsign"] == "TEST1"


def test_normalise_opensky():
    s = ["abc123", "TST ", "X", 1_700_000_000, 1_700_000_001, 5.0, 52.0, 3000.0, False, 200.0, 90.0, 0, None, 3050.0, None, False, 0, 4]
    r = normalise_opensky({"states": [s]})[0]
    assert r["category"] == "A3" and r["alt_m"] == 3050.0


def test_store_rebuilds_tracks():
    st = AdsbStore()
    st.add([{"icao24": "abc123", "t": t, "lat": 52 + t / 1e4, "lon": 5, "alt_m": 1000, "callsign": "X", "category": "A3"} for t in range(10)])
    st.add([{"icao24": "abc123", "t": 0, "lat": 0, "lon": 0, "alt_m": 0}])  # duplicate ignored
    trs = st.tracks()
    assert len(trs) == 1 and len(trs[0].points) == 10 and trs[0].category == "A3"


def _payload(node="phone-1", t=None, nonce="n1", seq=1, lat=52.0, lon=5.0):
    return {"v": 1, "node_id": node, "seq": seq, "nonce": nonce, "t": t or time.time(), "lat": lat, "lon": lon, "alt_m": 3,
            "audio": {"duration_s": 8.0, "snr_db": 12.0, "class_probs": {"jet": 0.7, "prop": 0.1, "helicopter": 0.05,
                      "drone": 0.05, "bird": 0.04, "wind": 0.03, "road": 0.03}}}


def test_node_gateway_accepts_signed_and_blocks_attacks():
    gw = NodeGateway(keys={"phone-1": "s3cret"}, allow_unsigned=False)
    p = _payload()
    p["sig"] = sign(p, "s3cret")
    ev, st = gw.verify(p)
    assert ev.node_id == "phone-1" and st.lat == 52.0

    with pytest.raises(NodeRejected, match="replay"):  # same nonce again
        gw.verify(p)
    bad = _payload(nonce="n2", seq=2)
    bad["sig"] = sign(bad, "wrong")
    with pytest.raises(NodeRejected, match="signature"):
        gw.verify(bad)
    old = _payload(nonce="n3", seq=3, t=time.time() - 3600)
    old["sig"] = sign(old, "s3cret")
    with pytest.raises(NodeRejected, match="timestamp"):
        gw.verify(old)
    moved = _payload(nonce="n4", seq=4, lat=52.1)
    moved["sig"] = sign(moved, "s3cret")
    with pytest.raises(NodeRejected, match="moved"):
        gw.verify(moved)
    stale = _payload(nonce="n5", seq=1)
    stale["sig"] = sign(stale, "s3cret")
    with pytest.raises(NodeRejected, match="sequence"):
        gw.verify(stale)
    with pytest.raises(NodeRejected, match="unknown node"):
        gw.verify(_payload(node="intruder", nonce="n6"))


def test_node_gateway_validates_probs_and_bands():
    gw = NodeGateway(keys={}, allow_unsigned=True)
    p = _payload(nonce="a")
    p["audio"]["class_probs"] = {"jet": 5.0}
    with pytest.raises(NodeRejected, match="class_probs"):
        gw.verify(p)
    p = _payload(nonce="b")
    p["audio"] = {"band_db": [-40, -42, -45, -50, -55, -60, -65, -70]}
    ev, _ = gw.verify(p)
    assert abs(sum(ev.class_probs.values()) - 1) < 0.01


def test_classify_bands_shapes():
    low = classify_bands([-20, -22, -35, -45, -55, -60, -65, -70])
    high = classify_bands([-70, -65, -60, -50, -40, -30, -20, -22])
    assert abs(sum(low.values()) - 1) < 0.01
    assert low["wind"] + low["jet"] + low["helicopter"] > high["wind"] + high["jet"] + high["helicopter"]
    assert high["drone"] + high["bird"] > low["drone"] + low["bird"]


def test_band_energies_find_tone():
    sr = 16000
    t = np.arange(sr) / sr
    b = band_energies_db(np.sin(2 * math.pi * 3000 * t), sr)
    assert int(np.argmax(b)) == 6  # 2-4 kHz band


def test_extract_events_finds_bursts():
    sr = 8000
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, sr * 120).astype(np.float32)
    for start in (30, 80):  # two 6-s loud passes
        n = np.arange(sr * 6)
        x[start * sr:(start + 6) * sr] += 0.3 * np.sin(2 * math.pi * 200 * n / sr) * np.hanning(len(n))
    evs = extract_events(x, sr, "rec", t0=1000.0, backend="bands", min_duration_s=2.0)
    assert len(evs) == 2
    assert abs(evs[0].t_obs - 1033) < 2 and abs(evs[1].t_obs - 1083) < 2


def _flyover_level_db(t, t_cpa, cpa_m, speed, peak_db):
    """Spherical spreading only: the slow swell of an aircraft pass."""
    return peak_db - 10 * np.log10(1 + ((t - t_cpa) * speed / cpa_m) ** 2)


def test_extract_events_finds_slow_overlapping_flyovers():
    # Two overlapping passes two minutes apart, each within 6 dB of its peak for over a minute.
    # A 60 s rolling-median floor rises with such a swell and missed both.
    sr = 8000
    rng = np.random.default_rng(1)
    n = sr * 900
    t = np.arange(n) / sr
    lvl = 10 * np.log10(10 ** (_flyover_level_db(t, 400, 3000, 120, 18) / 10)
                        + 10 ** (_flyover_level_db(t, 530, 2000, 100, 15) / 10) + 1)
    x = (0.003 * rng.normal(0, 1, n) * 10 ** (lvl / 20)).astype(np.float32)
    evs = extract_events(x, sr, "rec", t0=0.0, backend="bands")
    assert len(evs) == 2
    assert abs(evs[0].t_obs - 400) < 6 and abs(evs[1].t_obs - 530) < 6
    assert evs[0].snr_db > 12 and evs[0].duration_s > 20


def test_extract_events_quiet_recording_has_none():
    sr = 8000
    x = np.random.default_rng(2).normal(0, 0.01, sr * 600).astype(np.float32)
    assert extract_events(x, sr, "rec", t0=0.0, backend="bands") == []


def test_trigger_gating():
    st = Station("n", 52, 5)
    ev = AcousticEvent("e", "n", 100.0, {"jet": 0.9, "wind": 0.1})
    assert should_run_vision(101.0, st, [ev], [])[0]
    assert not should_run_vision(500.0, st, [ev], [])[0]
    assert not should_run_vision(101.0, st, [ev], [], last_run_t=99.0)[0]


def test_metrics():
    assert prf(8, 2, 2)["f1"] == pytest.approx(0.8)
    assert parse_truth("adsb:abc123:jet") == ("adsb", "abc123", "jet")
    assert parse_truth("unknown:drone:d1") == ("unknown", "d1", "drone")
    assert parse_truth("noise:bird") == ("noise", None, "bird")


def test_evaluate_on_scenario(scenario):
    from skywatch.pipeline import run_fusion
    out = run_fusion(scenario.stations, scenario.tracks, scenario.events)
    m = evaluate(scenario.events, out.results)
    # Loose single-seed regression floor (seed 101 is a hard one for unknown recall:
    # 3/10). The pooled held-out benchmark in docs/evaluation.md is the real measurement.
    assert m.track_matching["precision"] > 0.65 and m.track_matching["recall"] > 0.65
    assert m.unknown_flag["recall"] >= 0.25 and m.false_alarm_rate_noise < 0.25

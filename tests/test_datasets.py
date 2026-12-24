import json

from skywatch.cli import main
from skywatch.datasets import card, suggestions, validate, write_labels
from skywatch.sim.synthetic import generate


def _session(tmp_path, labelled=True):
    sc = generate(seed=5, duration_s=900)
    d = tmp_path / "s"
    d.mkdir()
    (d / "stations.json").write_text(json.dumps([s.to_dict() for s in sc.stations]))
    with open(d / "adsb.jsonl", "w") as f:
        for tr in sc.tracks:
            for p in tr.points:
                f.write(json.dumps({"icao24": tr.icao24, "t": p.t, "lat": p.lat, "lon": p.lon, "alt_m": p.alt_m, "gs_mps": p.gs_mps,
                                    "track_deg": p.track_deg, "callsign": tr.callsign, "category": tr.category,
                                    "nic": p.nic, "nacp": p.nacp}) + "\n")
    with open(d / "events.jsonl", "w") as f:
        for e in sc.events:
            dd = e.to_dict()
            if not labelled:
                dd["truth"] = None
            f.write(json.dumps(dd) + "\n")
    return d


def test_validate_card_and_privacy(tmp_path):
    d = _session(tmp_path)
    v = validate(d)
    assert v["ok"], v
    assert any("license" in w for w in v["warnings"])
    (d / "session.json").write_text(json.dumps({"name": "test", "license": "CC-BY-4.0", "consent": "own garden",
                                                "location_precision_km": 2}))
    c = card(d)
    assert "# Dataset card: test" in c and "CC-BY-4.0" in c and "No raw audio" in c
    for st in generate(seed=5, duration_s=900).stations:        # rounded, never the exact node position
        assert f"{st.lat:.6f}"[:8] not in c or round(st.lat, 3) == round(st.lat, 6)
        assert f"| {st.lat} |" not in c
    (d / "clip.wav").write_bytes(b"RIFF")
    assert not validate(d)["ok"]


def test_labelling_round_trip(tmp_path, monkeypatch, capsys):
    d = _session(tmp_path, labelled=False)
    rows = suggestions(d)
    assert rows and all("candidates" in r for r in rows)
    first = next(r for r in rows if r["candidates"])
    assert write_labels(d, {first["event_id"]: "adsb:" + first["candidates"][0]["icao24"]}) == 1
    try:
        write_labels(d, {first["event_id"]: "aliens"})
        raise AssertionError("bad label accepted")
    except ValueError:
        pass
    answers = iter(["a1", "n:bird", "bogus", "u:drone", "s"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main(["label", "--session", str(d)]) == 0
    assert "saved 3 label(s)" in capsys.readouterr().out
    assert validate(d)["labelled"] == 4
    assert main(["dataset", "card", "--session", str(d)]) == 0 and (d / "DATASET.md").exists()

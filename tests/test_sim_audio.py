import statistics

import numpy as np

from skywatch.eval.metrics import parse_truth
from skywatch.fusion.sound_delay import effective_c
from skywatch.geo import bearing_deg
from skywatch.ingest.audio_events import extract_events, read_wav
from skywatch.perception.audio_classifier import band_energies_db
from skywatch.sim.audio import SR, detection_summary, label_events, render, source_block
from skywatch.sim.synthetic import _cpa, generate


def test_source_blocks_are_seamless_and_class_shaped():
    rng = np.random.default_rng(0)
    for cls in ("jet", "prop", "helicopter", "drone", "bird", "wind", "road"):
        b = source_block(cls, rng)
        assert abs(float(np.sqrt(np.mean(b.astype(np.float64) ** 2))) - 1) < 1e-3
        # tiling must not click: the jump across the seam is like any other sample step
        steps = np.abs(np.diff(b))
        assert abs(float(b[0] - b[-1])) < 6 * float(np.percentile(steps, 99)) + 1e-6, cls
    low = band_energies_db(source_block("wind", rng)[:SR * 4], SR)
    high = band_energies_db(source_block("bird", rng)[:SR * 4], SR)
    assert int(np.argmax(low)) <= 1 and int(np.argmax(high)) >= 6


def test_rendered_scenario_round_trip(tmp_path):
    # Short scenarios: render -> extract -> label. Two of them, because one yields only a handful of
    # aircraft events and a single overlapped pass would then decide the median timing error.
    errors: list[float] = []
    detected = 0
    for seed in (3, 4):
        sc = generate(seed=seed, n_adsb=6, n_drones=1, n_dark_heli=0, n_noise=4, duration_s=900)
        rendered = render(sc, tmp_path / str(seed))
        wx = sc.context["weather"]
        assert wx["wind_speed_mps"] > 0        # the render must carry the scenario's wind, not just its temperature
        tracks = {t.icao24: t for t in sc.tracks + sc.hidden_tracks}
        for sa in rendered:
            off = sc.true_clock_offsets[sa.station.node_id]
            # each pass peaks where the sound physically arrives: closest approach + travel time,
            # stamped by the node's own clock (the generator's convention for t_obs)
            peak_local = {}
            for s in sa.sources:
                peak_local[s.truth] = sa.t0_local + float(s.t[int(np.argmax(s.level_db))])
                kind, ident, _ = parse_truth(s.truth)
                if kind in ("adsb", "unknown") and ident not in sc.true_positions:  # spoofed: reported points are fake
                    t_cpa, r = _cpa(tracks[ident], sa.station)
                    src = tracks[ident].position_at(t_cpa)
                    assert src is not None
                    c = effective_c(wx["temp_c"], wx["wind_speed_mps"], wx["wind_from_deg"],
                                    bearing_deg(sa.station.lat, sa.station.lon, src[0], src[1]))
                    assert abs(peak_local[s.truth] - (t_cpa + r / c + off)) < 0.15
            x, sr = read_wav(sa.wav)
            assert sr == SR and len(x) == int((sc.duration_s + 300) * SR)
            evs = extract_events(x, sr, sa.station.node_id, sa.t0_local, backend="bands")
            label_events(evs, sa)
            summary = detection_summary(sa, evs)
            detected += sum(v["dominant_detected"] for k, v in summary.items() if k != "_events")
            for e in evs:
                assert parse_truth(e.truth or "")[0] in ("adsb", "unknown", "noise")
                if e.truth in peak_local and not e.truth.startswith("noise:"):
                    errors.append(e.t_obs - peak_local[e.truth])
    assert detected >= 3
    # the extractor times an event at the loudness peak of the source it is labelled with
    assert errors and statistics.median(abs(err) for err in errors) < 2.0

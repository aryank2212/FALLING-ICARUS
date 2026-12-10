from fastapi.testclient import TestClient

from skywatch.cli import main
from skywatch.fusion.gnss_timeseries import episodes, interference_timeseries, to_csv
from skywatch.models import Track, TrackPoint
from skywatch.sim.synthetic import generate


def _track(icao, t0, n, nic, lat=52.0, lon=5.0):
    return Track(icao, "", "A3", [TrackPoint(t0 + 10 * i, lat + 0.001 * i, lon, 10_000, 200, 0, nic=nic) for i in range(n)])


def test_bins_count_degraded_aircraft():
    tracks = [_track(f"a{i}", 0, 120, 8) for i in range(4)]          # healthy all along
    tracks += [_track(f"j{i}", 600, 30, 1) for i in range(3)]       # jammed 600..890 s
    bins = interference_timeseries(tracks, bin_s=300)
    assert [b.degraded for b in bins] == [0, 0, 3, 0]
    assert bins[2].aircraft == 7 and bins[2].fraction_degraded == round(3 / 7, 3) and bins[2].cells
    eps = episodes(bins)
    assert len(eps) == 1 and eps[0]["t_start"] == 600 and eps[0]["peak_degraded"] == 3


def test_empty_and_csv():
    assert interference_timeseries([]) == []
    bins = interference_timeseries([_track("a", 0, 40, 2)], bin_s=100)
    csv = to_csv(bins)
    assert csv.splitlines()[0].startswith("t_start,") and len(csv.splitlines()) == len(bins) + 1


def test_synthetic_jamming_episode_found():
    bins = interference_timeseries(generate(seed=7).tracks)
    assert episodes(bins), "the synthetic scenario contains a jamming patch"


def test_cli_and_api(tmp_path, capsys):
    p = tmp_path / "g.csv"
    assert main(["gnss-trend", "--seed", "7", "--out", str(p)]) == 0
    assert "episode" in capsys.readouterr().out and p.read_text().startswith("t_start")
    from skywatch.dashboard.app import create_app
    c = TestClient(create_app(generate(seed=7), data_dir=tmp_path / "d", brain_kind="scripted"))
    j = c.get("/api/gnss/timeseries?bin_s=600").json()
    assert j["bins"] and "episodes" in j
    assert c.get("/api/gnss/timeseries.csv").headers["content-type"].startswith("text/csv")
    assert c.get("/api/gnss/timeseries?bin_s=1").status_code == 422

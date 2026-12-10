import json
import xml.etree.ElementTree as ET

from fastapi.testclient import TestClient

from skywatch.cli import main
from skywatch.export import build_geojson, geojson_to_kml
from skywatch.fusion.anomaly import build_incidents
from skywatch.pipeline import run_fusion
from skywatch.sim.synthetic import generate


def _world_out():
    w = generate(seed=7, duration_s=900)
    out = run_fusion(w.stations, w.tracks, w.events)
    out.incidents = build_incidents(out.results, {e.event_id: e for e in w.events}, {s.node_id: s for s in out.stations})
    return w, out


def test_geojson_layers_and_no_truth():
    w, out = _world_out()
    fc = build_geojson(w, out)
    layers = {f["properties"]["layer"] for f in fc["features"]}
    assert {"node", "track"} <= layers
    assert fc["properties"]["synthetic"] is True
    assert "truth" not in json.dumps(fc)
    for f in fc["features"]:
        if f["geometry"]["type"] == "Point":
            lon, lat = f["geometry"]["coordinates"][:2]
            assert -180 <= lon <= 180 and -90 <= lat <= 90
        if f["properties"]["layer"] == "track":
            assert len(f["properties"]["times"]) == len(f["geometry"]["coordinates"])
    only = build_geojson(w, out, layers={"nodes"})
    assert {f["properties"]["layer"] for f in only["features"]} == {"node"}


def test_time_window_trims_tracks():
    w, out = _world_out()
    t_mid = sum(e.t_obs for e in w.events) / len(w.events)
    full = build_geojson(w, out, layers={"tracks"})
    part = build_geojson(w, out, t0=t_mid - 60, t1=t_mid + 60, layers={"tracks"})
    n = lambda fc: sum(len(f["geometry"]["coordinates"]) for f in fc["features"])  # noqa: E731
    assert 0 < n(part) < n(full)


def test_kml_is_valid_xml():
    w, out = _world_out()
    kml = geojson_to_kml(build_geojson(w, out))
    root = ET.fromstring(kml)
    ns = {"k": "http://www.opengis.net/kml/2.2"}
    assert root.findall(".//k:Placemark", ns)
    assert "SYNTHETIC" in root.find(".//k:Document/k:name", ns).text


def test_cli_and_api(tmp_path, capsys):
    p = tmp_path / "x.kml"
    assert main(["export", "--seed", "3", "--out", str(p)]) == 0
    assert p.read_text().startswith("<?xml") and "features (kml)" in capsys.readouterr().out
    from skywatch.dashboard.app import create_app
    c = TestClient(create_app(generate(seed=7, duration_s=900), data_dir=tmp_path / "d", brain_kind="scripted"))
    r = c.get("/api/export.geojson?layers=nodes,incidents")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/geo+json")
    assert {f["properties"]["layer"] for f in r.json()["features"]} <= {"node", "incident"}
    assert c.get("/api/export.kml").text.startswith("<?xml")
    assert c.get("/api/export.geojson?layers=people").status_code == 400

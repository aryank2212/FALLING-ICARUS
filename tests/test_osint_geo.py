import datetime as dt
import json
from pathlib import Path

import httpx
import pytest

from skywatch.imaging.sun import solar_position
from skywatch.osint.fetch import SafeFetcher
from skywatch.osint.geo import (
    Candidate,
    Gazetteer,
    Overpass,
    haversine_m,
    map_links,
    pair_search,
    parse_offset,
    rank_candidates,
    subsolar_point,
    sun_band,
    tz_offset_countries,
)

PUBLIC = lambda host: ["93.184.216.34"]  # noqa: E731


def fetcher(handler):
    return SafeFetcher(resolver=PUBLIC, transport=httpx.MockTransport(handler))


def test_subsolar_point_has_the_sun_overhead():
    t = dt.datetime(2024, 3, 20, 12, 0, tzinfo=dt.UTC)
    la, lo = subsolar_point(t)
    assert abs(la) < 0.5 and 0 < lo < 3          # equinox; equation of time puts it just east of Greenwich
    assert solar_position(la, lo, t)["elevation_deg"] > 89.8


def test_sun_band_matches_the_solar_model_and_shrinks_to_arcs():
    t = dt.datetime(2024, 6, 21, 9, 0, tzinfo=dt.UTC)
    b = sun_band(t, 35.0, 1.0)
    assert abs(b["check_elevation_deg"] - 35.0) < 0.3
    assert b["outer"] and b["inner"] and not b.get("arcs")
    for la, lo in b["outer"][::20]:
        if abs(la) < 80:
            assert abs(solar_position(la, lo, t)["elevation_deg"] - 34.0) < 0.6   # outer ring = elevation - tol
    arc = sun_band(t, 35.0, 1.0, shadow_azimuth_deg=300.0)
    assert arc["arcs"] and all(len(a) > 1 for a in arc["arcs"])
    with pytest.raises(ValueError):
        sun_band(t, 0.0)


def test_timezone_offsets_to_countries():
    if not Path("/usr/share/zoneinfo/zone.tab").exists() and not Path("/usr/share/zoneinfo/zone1970.tab").exists():
        pytest.skip("no zone table on this system")
    r = tz_offset_countries(parse_offset("+05:30"), dt.datetime(2024, 1, 1, tzinfo=dt.UTC))
    ccs = {c["country"] for c in r["countries"]}
    assert {"IN", "LK"} <= ccs and "PK" not in ccs
    assert parse_offset("UTC-3") == -180 and parse_offset("-0430") == -270


def test_gazetteer_drops_dwellings_coarsens_and_caches(tmp_path):
    calls = []

    def handler(req):
        calls.append(str(req.url))
        return httpx.Response(200, json=[
            {"lat": "52.5142164", "lon": "13.3819733", "category": "highway", "type": "secondary", "name": "Wilhelmstraße",
             "display_name": "Wilhelmstraße, Mitte, Berlin, 10117, Deutschland", "importance": 0.5, "boundingbox": ["52.51", "52.52", "13.38", "13.39"],
             "address": {"country_code": "de"}},
            {"lat": "52.5", "lon": "13.4", "category": "building", "type": "house", "name": "12", "display_name": "12, Somewhere"}])
    g = Gazetteer(fetcher(handler), tmp_path / "cache.json", hide_addresses=True)
    hits = g.search("Wilhelmstraße", ["DE"])
    assert len(hits) == 1 and g.dropped_dwellings == 1
    assert hits[0].lat == 52.51 and hits[0].country_code == "DE" and "Berlin" in hits[0].area
    assert "countrycodes=de" in calls[0]
    g.search("Wilhelmstraße", ["DE"])
    assert len(calls) == 1                         # second identical query served from the cache
    assert json.loads((tmp_path / "cache.json").read_text())


def test_pair_search_finds_close_pairs():
    from skywatch.osint.geo import Place

    class Fake:
        def search(self, q, cc=None, limit=25):
            if q == "Alpha Bakery":
                return [Place(q, 52.5, 13.4, "shop"), Place(q, 48.1, 11.5, "shop")]
            return [Place(q, 52.5012, 13.4005, "highway"), Place(q, 50.0, 8.0, "highway")]
    pairs = pair_search(Fake(), ["Alpha Bakery", "Bravo Street"], None, 250)
    assert len(pairs) == 1 and pairs[0]["distance_m"] < 250 and abs(pairs[0]["lat"] - 52.5006) < 0.001


def test_overpass_cooccurrence_queries_are_structured_and_residential_is_refused():
    seen = []

    def post(ep, ql):
        seen.append(ql)
        return {"elements": [{"type": "node", "id": 1, "lat": 52.5163, "lon": 13.3777, "tags": {"name": "Brandenburger Tor", "historic": "monument"}},
                             {"type": "way", "id": 2, "center": {"lat": 52.5162, "lon": 13.3790}, "tags": {"name": "Pariser Platz", "place": "square"}}]}
    o = Overpass(endpoints=["https://x.invalid/api"], post=post)
    r = o.cooccurrence(['Brandenburger "Tor"', "Pariser Platz"], 200, around=(52.5163, 13.3777, 3000))
    assert r["matches"][0]["n"] == 2 and '\\"Tor\\"' in seen[0]   # quotes escaped, never raw model text
    with pytest.raises(ValueError):
        o.feature_search([{"key": "building", "value": "house"}], 100, country="DE")
    with pytest.raises(ValueError):
        o.feature_search([{"key": "name", "value": "x"}], 100, country="DE")
    with pytest.raises(ValueError):
        o.cooccurrence(["Only one"], 100, country="DE")


def test_overpass_circuit_breaker():
    def boom(ep, ql):
        raise httpx.ConnectError("down")
    o = Overpass(endpoints=["https://down.invalid/api"], post=boom)
    Overpass._down.pop("https://down.invalid/api", None)
    with pytest.raises(LookupError):
        o.run("[out:json];node(1);out;")
    o2 = Overpass(endpoints=["https://down.invalid/api"], post=lambda e, q: {"elements": []})
    with pytest.raises(LookupError, match="do not retry"):
        o2.run("[out:json];node(1);out;")
    Overpass._down.pop("https://down.invalid/api", None)


def test_rank_candidates_merges_supports_and_keeps_claimed_reference():
    berlin = (52.5142, 13.3820)
    cands = [Candidate(*berlin, 60, "Wilhelmstraße", "gazetteer_street", "DE", evidence=[{"kind": "gazetteer_street", "query": "wilhelmstraße"}]),
             Candidate(52.5072, 13.3857, 60, "Frühstück 3000", "gazetteer", "DE", evidence=[{"kind": "gazetteer", "query": "frühstück"}]),
             Candidate(48.07, 11.52, 60, "Bäckerei Müller (Munich)", "gazetteer", "DE", evidence=[{"kind": "gazetteer", "query": "bäckerei müller"}]),
             Candidate(52.5174, 13.3951, 29000, "claimed: Berlin", "claimed", "DE", evidence=[{"kind": "claimed"}])]
    r = rank_candidates(cands, [{"country": "DE", "share": 0.9}])
    assert r[0].label == "Wilhelmstraße" and any(e["kind"] == "nearby_support" for e in r[0].evidence)
    munich = next(c for c in r if "Munich" in c.label)
    assert munich.score < r[0].score
    assert r[-1].kind == "claimed" and r[-1].score == 0          # reference marker, never a candidate
    assert r[0].links["google_street_view"].startswith("https://")


def test_rank_candidates_sun_band_penalty():
    t = dt.datetime(2024, 6, 21, 9, 0, tzinfo=dt.UTC)
    band = sun_band(t, 35.0, 1.0)
    inside = band["outer"][0]
    far = (inside[0] + 40 if inside[0] < 40 else inside[0] - 40, inside[1])
    r = rank_candidates([Candidate(inside[0], inside[1], 100, "in", "gazetteer"), Candidate(far[0], far[1], 100, "out", "gazetteer")], [], t, band)
    assert r[0].label in ("in", "out")
    assert next(c for c in r if c.label == "out").score <= next(c for c in r if c.label == "in").score


def test_map_links_and_haversine():
    links = map_links(52.5, 13.4, dt.datetime(2024, 5, 12, 8, 30, tzinfo=dt.UTC))
    assert all(v.startswith("https://") for v in links.values()) and "suncalc" in links
    assert abs(haversine_m((0, 0), (0, 1)) - 111_195) < 50


def test_brand_name_is_not_a_location():
    from skywatch.osint.geo import Candidate, is_commercial, rank_candidates
    assert is_commercial("office=company") and is_commercial("shop=supermarket") and is_commercial("landuse=industrial")
    assert not is_commercial("highway=residential") and not is_commercial("place=city")
    # a lone brand match must not win a confident score, even against the country prior
    brand = Candidate(48.78, 2.21, 500, "Dassault Systèmes (France)", "brand", "FR",
                      evidence=[{"kind": "brand", "query": "dassault"}])
    r = rank_candidates([brand], [])
    assert r[0].score < 1.0                       # brand base 0.35, no corroboration

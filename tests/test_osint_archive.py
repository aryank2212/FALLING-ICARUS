import json

import httpx
import pytest

from skywatch.osint.archive import archive_report
from skywatch.osint.fetch import SafeFetcher

CDX = [["timestamp", "statuscode", "digest", "mimetype"],
       ["20200101000000", "200", "AAA", "text/html"], ["20200601000000", "200", "AAA", "text/html"],
       ["20210101000000", "200", "BBB", "text/html"], ["20220101000000", "404", "CCC", "text/html"],
       ["20230101000000", "200", "BBB", "text/html"]]


def collapse(rows):
    out, last = [rows[0]], None
    for r in rows[1:]:
        if r[2] != last:
            out.append(r)
            last = r[2]
    return out


def fetcher(avail, cdx, seen=None):
    def h(req):
        if seen is not None:
            seen.append(str(req.url))
        if req.headers["host"] == "archive.org":
            return httpx.Response(200, json=avail)
        p = dict(req.url.params)
        if p.get("limit") == "-1":
            return httpx.Response(200, content=json.dumps(cdx[:1] + cdx[-1:] if cdx else []).encode())
        rows = collapse(cdx) if cdx and p.get("collapse") == "digest" else cdx
        return httpx.Response(200, content=json.dumps(rows).encode())
    return SafeFetcher(lambda h_: ["93.184.215.14"], httpx.MockTransport(h))


def test_report():
    avail = {"archived_snapshots": {"closest": {"available": True, "status": "200", "timestamp": "20200101231047",
                                                "url": "http://web.archive.org/web/20200101231047/https://x.example/"}}}
    seen = []
    rep = archive_report("https://x.example/a?b=1", fetcher(avail, CDX, seen), when="20200101")
    assert rep.closest["captured_utc"] == "2020-01-01T23:10:47+00:00" and rep.closest["snapshot_url"].startswith("https://")
    t = rep.timeline
    assert t["first_seen_utc"].startswith("2020-01-01") and t["last_seen_utc"].startswith("2023")
    assert t["content_versions"] == 4  # AAA -> BBB -> CCC -> BBB (a change back counts)
    assert t["version_changes_per_year"] == {"2020": 1, "2021": 1, "2022": 1, "2023": 1}
    assert t["status_codes_across_versions"]["404"] == 1
    assert rep.save_now_url == "https://web.archive.org/save/https://x.example/a?b=1" and not rep.errors
    assert any("url=https%3A%2F%2Fx.example%2Fa%3Fb%3D1" in u for u in seen)  # target fully encoded as a parameter


def test_not_archived_and_bad_input():
    rep = archive_report("https://never.example/", fetcher({"archived_snapshots": {}}, []))
    assert rep.closest is None and rep.timeline == {"content_versions": 0}
    with pytest.raises(ValueError):
        archive_report("javascript:alert(1)", fetcher({}, []))
    rep = archive_report("https://x.example/", fetcher({}, []), when="2020-01-01")
    assert "closest" in rep.errors


def test_last_seen_exact_even_when_versions_truncated():
    many = [CDX[0]] + [[f"{2000 + i}0101000000", "200", f"D{i}", "text/html"] for i in range(30)]
    rep = archive_report("https://x.example/", fetcher({"archived_snapshots": {}}, many))
    assert rep.timeline["last_seen_utc"].startswith("2029")

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from skywatch.dashboard.app import create_app
from skywatch.sim.synthetic import generate


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(generate(seed=104), data_dir=tmp_path, brain_kind="scripted"))


def _jpeg_b64():
    buf = io.BytesIO()
    Image.new("RGB", (96, 64), (90, 120, 150)).save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def test_domain_validation_and_stubbed_report(client, monkeypatch):
    assert client.post("/api/osint/domain", json={"domain": "localhost"}).status_code == 400  # real validation, no network
    assert client.post("/api/osint/domain", json={}).status_code == 400
    assert client.post("/api/osint/domain", json=["not", "an", "object"]).status_code == 400
    import skywatch.osint.domain as dom
    monkeypatch.setattr(dom, "domain_report", lambda d, f=None, with_ct=True: dom.DomainReport(domain=d, signals=["x"]))
    r = client.post("/api/osint/domain", json={"domain": "example.com", "ct": False}).json()
    assert r["domain"] == "example.com" and r["signals"] == ["x"]


def test_link_offline_analysis(client):
    r = client.post("/api/osint/link", json={"url": "https://paypa1.com/login", "fetch": False}).json()
    assert r["risk"] == "high" and any(i["id"] == "brand_lookalike" for i in r["indicators"]) and r["chain"] == []


def test_archive_stubbed(client, monkeypatch):
    import skywatch.osint.archive as arc
    monkeypatch.setattr(arc, "archive_report", lambda url, f=None, when=None, with_timeline=True: arc.ArchiveReport(url=url, save_now_url="https://web.archive.org/save/" + url))
    r = client.post("/api/osint/archive", json={"url": "https://example.com/", "when": "20200101"}).json()
    assert r["save_now_url"].endswith("example.com/")
    assert client.post("/api/osint/archive", json={"url": "x" * 3000}).status_code == 400


def test_media_analysis_and_artifacts(client):
    r = client.post("/api/osint/media", json={"image_b64": _jpeg_b64()})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["provenance"]["format"] == "jpeg" and d["forensics"]["jpeg_quality_estimate"] == 85
    assert len(d["artifact_urls"]) == 2
    for u in d["artifact_urls"]:
        a = client.get(u)
        assert a.status_code == 200 and a.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_media_rejects_non_images(client):
    wav = b"RIFF" + b"\x24\x00\x00\x00" + b"WAVEfmt " + b"\x00" * 24
    assert client.post("/api/osint/media", json={"image_b64": base64.b64encode(wav).decode()}).status_code == 415
    assert client.post("/api/osint/media", json={"image_b64": "%%%not-base64"}).status_code == 400
    assert client.get("/api/osint/artifact/..%2F..%2Fetc/passwd").status_code in (400, 404)
    assert client.get("/api/osint/artifact/abc/x.py").status_code in (400, 404)


def test_post_stubbed_with_upload(client, monkeypatch):
    import skywatch.osint.post as post
    seen = {}

    def fake(url, media, claimed_time, claimed_place, f, out_dir):
        seen.update(url=url, media=media, claimed_time=claimed_time)
        return post.PostReport(url=url, claimed_time=claimed_time)
    monkeypatch.setattr(post, "verify_post", fake)
    r = client.post("/api/osint/post", json={"url": "https://news.example/a", "claimed_time": "2026-11-30T08:00:00Z",
                                             "image_b64": _jpeg_b64()}).json()
    assert r["url"] == "https://news.example/a" and seen["claimed_time"] == "2026-11-30T08:00:00Z"
    assert len(seen["media"]) == 1 and seen["media"][0].suffix == ".jpg"
    assert client.post("/api/osint/post", json={"url": "https://x.example", "claimed_time": "y" * 50}).status_code == 400

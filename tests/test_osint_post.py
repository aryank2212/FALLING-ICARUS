import io
import json
import struct

import httpx
from PIL import Image

from skywatch.osint.fetch import SafeFetcher
from skywatch.osint.post import reverse_search_links, verify_post

AUTHOR = "Jordan Example-Person"


def _ai_jpeg_with_old_exif() -> bytes:
    exif = Image.Exif()
    exif[0x9003] = "2019:03:10 08:00:00"  # DateTimeOriginal
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "gray").save(buf, "JPEG", quality=90, exif=exif)
    b = buf.getvalue()
    xmp = (b'http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta><rdf:Description Iptc4xmpExt:DigitalSourceType='
           b'"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/></x:xmpmeta>')
    seg = b"\xff\xe1" + struct.pack(">H", len(xmp) + 2) + xmp
    return b[:2] + seg + b[2:]


PAGE = f"""<html><head><title>Fallback title</title>
<meta property="og:title" content="Huge flood hits city centre">
<meta property="og:description" content="Pictures from this morning">
<meta property="og:image" content="/media/flood.jpg">
<meta property="og:site_name" content="Example News">
<meta property="article:published_time" content="2026-11-30T09:00:00Z">
<meta name="author" content="{AUTHOR}">
<meta property="article:author" content="https://social.example/@{AUTHOR}">
<meta name="twitter:creator" content="@jordan_example">
<script type="application/ld+json">{json.dumps({"@context": "https://schema.org", "@type": "NewsArticle",
  "headline": "Huge flood hits city centre", "datePublished": "2026-11-30T09:00:00Z",
  "author": {"@type": "Person", "name": AUTHOR, "url": "https://social.example/@jordan"}})}</script>
</head><body><a href="https://social.example/@jordan">{AUTHOR}</a></body></html>"""


def _fetcher(seen):
    img = _ai_jpeg_with_old_exif()

    def handler(req):
        host, path = req.headers["host"], req.url.path
        seen.append(f"{host}{path}")
        if host == "news.example" and path == "/story":
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=PAGE.encode())
        if host == "news.example" and path == "/media/flood.jpg":
            return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=img)
        if host == "archive.org":
            return httpx.Response(200, json={"archived_snapshots": {}})
        if host == "web.archive.org":  # CDX: page first captured in 2021, long before the claim
            rows = [["timestamp", "statuscode", "digest", "mimetype"], ["20210101000000", "200", "A", "text/html"]]
            return httpx.Response(200, content=json.dumps(rows).encode())
        return httpx.Response(404)
    return SafeFetcher(lambda h: ["93.184.215.14"], httpx.MockTransport(handler))


def test_verify_post_end_to_end(tmp_path):
    seen = []
    rep = verify_post("https://news.example/story", claimed_time="2026-11-30T08:00:00Z", f=_fetcher(seen), out_dir=tmp_path)
    assert not rep.errors, rep.errors
    p = rep.page
    assert p["title"] == "Huge flood hits city centre" and p["site_name"] == "Example News"
    assert p["published_time"] == "2026-11-30T09:00:00Z" and p["image_url"] == "https://news.example/media/flood.jpg"
    assert p["structured_data"][0]["headline"] == "Huge flood hits city centre"
    # privacy: author/creator/account data is never collected and profile links are never followed
    blob = json.dumps(rep.to_dict())
    assert AUTHOR not in blob and "jordan" not in blob.lower() and "author" not in json.dumps(p)
    assert not any("social.example" in s for s in seen)
    # reverse search hand-off links, fully encoded
    assert rep.reverse_search["tineye"] == "https://tineye.com/search?url=https%3A%2F%2Fnews.example%2Fmedia%2Fflood.jpg"
    m = rep.media[0]
    assert m["source"] == "post_image" and m["exif_datetime_original"] == "2019:03:10 08:00:00"
    assert m["provenance"]["digital_source_type"] == "trainedAlgorithmicMedia"
    ids = {x.id for x in rep.findings}
    assert {"declared_ai_generated", "archived_before_claim", "exif_vs_claim"} <= ids, ids
    assert (tmp_path / next(tmp_path.iterdir()).name / "verification.json").exists()


def test_userinfo_url_is_never_fetched(tmp_path):
    def boom(req):
        raise AssertionError("must not fetch")
    f = SafeFetcher(lambda h: ["93.184.215.14"], httpx.MockTransport(boom))
    rep = verify_post("https://news.example@evil.example/x", f=f, out_dir=tmp_path, with_archive=False)
    assert rep.link["risk"] == "high" and rep.page == {} and not rep.media


def test_local_media_and_reverse_links(tmp_path):
    img = tmp_path / "local.jpg"
    img.write_bytes(_ai_jpeg_with_old_exif())

    def handler(req):
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html><title>t</title></html>")
    f = SafeFetcher(lambda h: ["93.184.215.14"], httpx.MockTransport(handler))
    rep = verify_post("https://site.example/p", media_files=[img], f=f, out_dir=tmp_path, with_archive=False)
    assert rep.media[0]["source"] == "file1" and rep.reverse_search == {}  # no public image URL -> no hand-off links
    assert "no page metadata" in rep.page["note"]
    links = reverse_search_links("https://x.example/a b.jpg?x=1&y=2")
    assert all("a%20b.jpg%3Fx%3D1%26y%3D2" in v for v in links.values())

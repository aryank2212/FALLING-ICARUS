import json

import httpx

from skywatch.osint.fetch import SafeFetcher
from skywatch.osint.social import analyze_post, decode_time, identify, instagram_media_id

PUBLIC = lambda host: ["93.184.216.34"]  # noqa: E731


def fetcher(handler):
    return SafeFetcher(resolver=PUBLIC, transport=httpx.MockTransport(handler))


def test_ids_decode_to_times():
    assert decode_time("discord", ["1" * 18, "175928847299117063"])[0] == "2016-04-30T11:18:25.796+00:00"  # Discord's documented example
    p, g = identify("https://x.com/someone/status/1585341984679469056")
    assert p == "x" and decode_time(p, g)[0].startswith("2022-10-26")
    p, g = identify("https://www.tiktok.com/@a/video/6718335390845095173")
    assert p == "tiktok" and decode_time(p, g)[0].startswith("2019-07-27")
    p, g = identify("https://bsky.app/profile/example.com/post/3jzfcijpj2z2a")
    assert p == "bluesky" and decode_time(p, g)[0].startswith("2023-")
    p, g = identify("https://mastodon.social/@a/109501386090906011")
    assert p == "mastodon" and decode_time(p, g)[0].startswith("2022-12-12")
    p, g = identify("https://www.instagram.com/p/CC1hZTpgaQf/")
    assert p == "instagram" and decode_time(p, g)[0].startswith("2020-07") and instagram_media_id("CC1hZTpgaQf") > 0
    assert identify("https://youtu.be/dQw4w9WgXcQ") == ("youtube", ["dQw4w9WgXcQ"])
    assert decode_time("x", ["20"])[0] is None                   # pre-snowflake IDs carry no time
    assert identify("https://example.com/news/1")[0] is None


def test_bluesky_public_api_drops_author_fields():
    def handler(req):
        u = str(req.url)
        if "resolveHandle" in u:
            return httpx.Response(200, json={"did": "did:plc:abc"})
        assert "getPostThread" in u and "did%3Aplc%3Aabc" in u
        return httpx.Response(200, json={"thread": {"post": {
            "author": {"handle": "someone.bsky.social", "displayName": "Some One"},
            "record": {"text": "Smoke over the river", "createdAt": "2023-06-30T15:03:02Z", "langs": ["en"]},
            "indexedAt": "2023-06-30T15:03:03Z",
            "embed": {"images": [{"fullsize": "https://cdn.bsky.app/img/x.jpg", "alt": "smoke"}]}}}})
    r = analyze_post("https://bsky.app/profile/someone.bsky.social/post/3jzfcijpj2z2a", fetcher(handler))
    assert r.metadata["text"] == "Smoke over the river" and r.media[0]["url"].startswith("https://cdn.bsky.app/")
    blob = json.dumps(r.to_dict())
    assert "Some One" not in blob and "displayName" not in blob
    assert any("agrees" in f["detail"] for f in r.findings)


def test_mastodon_private_posts_are_refused():
    r = analyze_post("https://mastodon.social/@a/109501386090906011",
                     fetcher(lambda req: httpx.Response(200, json={"visibility": "private", "content": "x"})))
    assert r.errors and "not a public post" in r.errors[0] and "text" not in r.metadata


def test_youtube_oembed_and_upload_date():
    def handler(req):
        u = str(req.url)
        if "oembed" in u:
            return httpx.Response(200, json={"title": "Test video", "author_name": "Channel"})
        return httpx.Response(200, text='<meta itemprop="uploadDate" content="2009-10-24T23:57:33-07:00">',
                              headers={"content-type": "text/html"})
    r = analyze_post("https://www.youtube.com/watch?v=dQw4w9WgXcQ", fetcher(handler))
    assert r.metadata["title"] == "Test video" and r.metadata["upload_date"].startswith("2009-10-24")
    assert "Channel" not in json.dumps(r.to_dict()) and r.media[0]["kind"] == "thumbnail"


def test_id_and_platform_time_disagreement_is_flagged():
    def handler(req):
        if "resolveHandle" in str(req.url):
            return httpx.Response(200, json={"did": "did:plc:abc"})
        return httpx.Response(200, json={"thread": {"post": {"record": {"text": "x", "createdAt": "2025-01-01T00:00:00Z"}}}})
    r = analyze_post("https://bsky.app/profile/a.b/post/3jzfcijpj2z2a", fetcher(handler))
    assert any(f["severity"] == "medium" for f in r.findings)

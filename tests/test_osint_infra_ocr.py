import json
import shutil
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont

from skywatch.osint import infra
from skywatch.osint.fetch import SafeFetcher
from skywatch.osint.infra import favicon_hash, mmh3_32, permutations
from skywatch.osint.ocr import _junk, ocr_image, script_share

PUBLIC = lambda host: ["93.184.216.34"]  # noqa: E731


def fetcher(handler):
    return SafeFetcher(resolver=PUBLIC, transport=httpx.MockTransport(handler))


def test_murmur3_matches_the_reference_implementation():
    assert mmh3_32(b"foo") == -156908512 and mmh3_32(b"hello") == 613153351 and mmh3_32(b"") == 0
    assert isinstance(favicon_hash(b"\x00\x01icon"), int)


def test_permutations_cover_typosquat_families():
    p = permutations("paypal.com")
    assert {"paypa1.com", "paypal.net", "paypal-login.com", "payal.com"} <= set(p) and "paypal.com" not in p


def test_web_fingerprint_tech_trackers_and_favicon():
    html = ('<html lang="de"><head><title>Shop</title><meta name="generator" content="WordPress 6.5">'
            '<script src="https://www.googletagmanager.com/gtag/js?id=G-ABCDEF1234"></script>'
            "<script>gtag('config','G-ABCDEF1234'); fbq('init', '123456789012345');</script>"
            '<link rel="icon" href="/fav.ico"><script src="/wp-content/themes/x.js"></script>'
            '<img src="https://cdn.other-site.example/a.png"></head></html>')

    def handler(req):
        if req.url.path == "/fav.ico":
            return httpx.Response(200, content=b"\x00\x00\x01\x00icon-bytes", headers={"content-type": "image/x-icon"})
        return httpx.Response(200, text=html, headers={"content-type": "text/html", "server": "nginx", "set-cookie": "PHPSESSID=abc; path=/"})
    w = infra.web_fingerprint("https://shop.example/", fetcher(handler))
    assert {"WordPress", "nginx", "PHP", "Google Analytics"} <= set(w["technologies"])
    ids = {(t["kind"], t["id"]) for t in w["tracker_ids"]}
    assert ("Google Analytics 4", "G-ABCDEF1234") in ids and ("Meta Pixel", "123456789012345") in ids
    assert w["favicon"]["mmh3"] == favicon_hash(b"\x00\x00\x01\x00icon-bytes") and w["generator"] == "WordPress 6.5"
    assert "cdn.other-site.example" in w["third_party_hosts"] and w["html_lang"] == "de"


def test_mail_security_and_internetdb():
    def handler(req):
        if req.headers.get("host") == "internetdb.shodan.io":   # the fetcher pins the IP; the Host header keeps the name
            return httpx.Response(200, json={"ports": [22, 443], "hostnames": ["h"], "cpes": ["cpe:/a:nginx"], "tags": ["cloud"], "vulns": ["CVE-2023-1"]})
        name = req.url.params.get("name")
        rtype = req.url.params.get("type")
        if name == "_dmarc.shop.example":
            return httpx.Response(200, json={"Status": 0, "Answer": [{"type": 16, "data": '"v=DMARC1; p=none"'}]})
        if rtype == "TXT":
            return httpx.Response(200, json={"Status": 0, "Answer": [{"type": 16, "data": '"v=spf1 -all"'}]})
        return httpx.Response(200, json={"Status": 0, "Answer": []})
    f = fetcher(handler)
    m = infra.mail_security("shop.example", f)
    assert m["dmarc_policy"] == "none" and m["spoofable"] is True and m["spf"] == "v=spf1 -all"
    db = infra.internetdb("203.0.113.9", f)
    assert db["ports"] == [22, 443] and db["vulns"] == ["CVE-2023-1"]


def test_host_report_findings(monkeypatch):
    monkeypatch.setattr(infra, "_doh", lambda name, t, f: ["93.184.216.34"] if t == "A" else [])
    monkeypatch.setattr(infra, "web_fingerprint", lambda url, f: {"technologies": [], "tracker_ids": [{"kind": "x", "id": "1"}]})
    monkeypatch.setattr(infra, "tls_certificate", lambda h, f: {"valid": False, "error": "certificate does not verify: expired"})
    monkeypatch.setattr(infra, "mail_security", lambda d, f: {"spoofable": True})
    monkeypatch.setattr(infra, "history", lambda d, f: {"threat_pulses": {"count": 2, "names": []}})
    monkeypatch.setattr(infra, "well_known", lambda u, f: {})
    monkeypatch.setattr(infra, "ip_report", lambda ip, f: {"ip": ip, "internetdb": {"vulns": ["CVE-1"], "tags": ["phishing"]}})
    r = infra.host_report("shop.example", fetcher(lambda req: httpx.Response(500)))
    sev = {f["detail"].split(":")[0]: f["severity"] for f in r.findings}
    assert any("TLS certificate problem" in f["detail"] and f["severity"] == "high" for f in r.findings)
    assert any("phishing" in f["detail"] and f["severity"] == "high" for f in r.findings)
    assert r.links["virustotal"].endswith("shop.example") and sev


def test_script_share_and_junk_filter():
    assert script_share("चाँदनी चौक", "Devanagari") == 1.0       # vowel signs count with their letters
    assert script_share("Hauptbahnhof", "Devanagari") == 0.0
    assert _junk("||ll") and _junk("Il") and not _junk("राजीव चौक") and not _junk("Hauptbahnhof")


def _font() -> str | None:
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/noto/NotoSans-Bold.ttf",
              "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        if Path(p).exists():
            return p
    return None


@pytest.mark.skipif(not shutil.which("tesseract") or not _font(), reason="tesseract or a TrueType font not available")
def test_ocr_reads_a_rendered_sign():
    im = Image.new("RGB", (1200, 420), (240, 240, 235))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(_font(), 64)
    d.text((40, 40), "Hauptbahnhof", font=f, fill="black")
    d.text((40, 200), "Tel +49 30 1234567", font=f, fill=(20, 40, 120))
    r = ocr_image(im)
    text = r.text.replace(" ", "")
    assert "Hauptbahnhof" in text and "+49301234567" in text
    assert all(0 <= v <= 1 for ln in r.lines for v in ln.box)
    assert json.dumps(r.to_dict())

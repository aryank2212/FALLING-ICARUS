import httpx
import pytest

from skywatch.osint.fetch import FetchBlocked, SafeFetcher, check_url, is_public_ip

DNS = {"good.example": ["93.184.215.14"], "evil.example": ["127.0.0.1"], "mixed.example": ["93.184.215.14", "10.0.0.5"],
       "meta.example": ["169.254.169.254"], "v6.example": ["2606:2800:21f:cb07:6820:80da:af6b:8b2c"]}
resolver = lambda h: DNS[h]


@pytest.mark.parametrize("url,why", [
    ("file:///etc/passwd", "scheme"), ("ftp://good.example/", "scheme"), ("javascript:alert(1)", "scheme"),
    ("http://user:pw@good.example/", "credentials"), ("http://good.example:22/", "port"),
    ("http://localhost/", "not public"), ("http://printer.local/", "not public"), ("http://127.0.0.1/", "non-public"),
    ("http://evil.example/", "non-public"), ("http://mixed.example/", "non-public"), ("http://meta.example/", "non-public"),
    ("http://[::1]/", "non-public"), ("http://[::ffff:127.0.0.1]/", "non-public"), ("http://100.64.1.1/", "non-public"),
    ("http://0.0.0.0/", "non-public"),
])
def test_blocked(url, why):
    with pytest.raises(FetchBlocked, match=why):
        check_url(url, resolver)


def test_public_ok():
    assert check_url("https://good.example/x", resolver)[3] == ["93.184.215.14"]
    assert check_url("https://v6.example/", resolver)[2] == "v6.example"
    assert is_public_ip("8.8.8.8") and not is_public_ip("192.168.1.1")


def _transport(routes):
    def handler(req: httpx.Request) -> httpx.Response:
        host = req.headers["host"]
        assert req.url.host[0].isdigit() or ":" in req.url.host  # connection pinned to an IP
        assert "cookie" not in req.headers
        return routes[(host, req.url.path)]()
    return httpx.MockTransport(handler)


def test_redirect_chain_recorded_and_pinned():
    routes = {("good.example", "/a"): lambda: httpx.Response(301, headers={"location": "/b", "set-cookie": "s=1"}),
              ("good.example", "/b"): lambda: httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>ok</html>")}
    r = SafeFetcher(resolver, _transport(routes)).get("http://good.example/a")
    assert r.status == 200 and r.final_url == "http://good.example/b" and [h.status for h in r.chain] == [301, 200]
    assert r.text() == "<html>ok</html>"


def test_redirect_to_private_is_blocked_mid_chain():
    routes = {("good.example", "/"): lambda: httpx.Response(302, headers={"location": "http://evil.example/admin"})}
    with pytest.raises(FetchBlocked, match="non-public"):
        SafeFetcher(resolver, _transport(routes)).get("http://good.example/")


def test_redirect_loop_and_size_cap():
    routes = {("good.example", "/loop"): lambda: httpx.Response(302, headers={"location": "/loop"}),
              ("good.example", "/big"): lambda: httpx.Response(200, content=b"x" * 5000)}
    f = SafeFetcher(resolver, _transport(routes), max_bytes=1000, max_hops=3)
    with pytest.raises(FetchBlocked, match="redirects"):
        f.get("http://good.example/loop")
    r = f.get("http://good.example/big")
    assert r.truncated and len(r.body) == 1000


def test_falls_back_to_next_vetted_ip_on_connect_error():
    tried = []

    def handler(req):
        tried.append(req.url.host)
        if req.url.host == "93.184.215.14":
            raise httpx.ConnectError("unreachable")
        return httpx.Response(200, content=b"ok")
    dns = lambda h: ["2606:2800:21f:cb07:6820:80da:af6b:8b2c", "93.184.215.14"]
    r = SafeFetcher(dns, httpx.MockTransport(handler)).get("https://good.example/")
    assert r.status == 200 and tried == ["93.184.215.14", "2606:2800:21f:cb07:6820:80da:af6b:8b2c"]  # IPv4 tried first


def test_no_fallback_after_non_connect_errors():
    tried = []

    def handler(req):
        tried.append(req.url.host)
        raise httpx.ReadTimeout("slow")
    r = SafeFetcher(lambda h: ["93.184.215.14", "93.184.215.15"], httpx.MockTransport(handler)).get("http://good.example/")
    assert r.status is None and len(tried) == 1 and "ReadTimeout" in r.chain[0].error

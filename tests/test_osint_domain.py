import datetime as dt
import json

import httpx
import pytest

from skywatch.osint import domain as dom
from skywatch.osint.fetch import SafeFetcher

NOW = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)


def test_normalize():
    assert dom.normalize_domain("HTTPS://User@WWW.Example.com:443/path?q") == "www.example.com"
    assert dom.normalize_domain("bücher.de") == "xn--bcher-kva.de"
    for bad in ("localhost", "1.2.3.4", "-bad.com", "a..b", "x" * 64 + ".com"):
        with pytest.raises(ValueError):
            dom.normalize_domain(bad)


RDAP = {
    "ldhName": "PHISHY.EXAMPLE", "status": ["active", "client transfer prohibited"],
    "events": [{"eventAction": "registration", "eventDate": "2026-11-25T10:00:00Z"},
               {"eventAction": "expiration", "eventDate": "2027-11-25T10:00:00Z"}],
    "nameservers": [{"ldhName": "NS2.HOST.EXAMPLE"}, {"ldhName": "NS1.HOST.EXAMPLE"}],
    "secureDNS": {"delegationSigned": False},
    "entities": [
        {"roles": ["registrar"], "vcardArray": ["vcard", [["fn", {}, "text", "Example Registrar LLC"]]],
         "publicIds": [{"type": "IANA Registrar ID", "identifier": "9999"}]},
        {"roles": ["registrant"], "vcardArray": ["vcard", [["kind", {}, "text", "individual"], ["fn", {}, "text", "Jane Person"],
                                                          ["email", {}, "text", "jane@example.org"], ["tel", {}, "uri", "tel:+15551234"]]]},
    ],
}
CT = [{"issuer_name": "C=US, O=Let's Encrypt, CN=R11", "name_value": "phishy.example\nlogin.phishy.example", "not_before": "2026-11-26T00:00:00"},
      {"issuer_name": "C=US, O=Let's Encrypt, CN=R10", "name_value": "*.phishy.example\nadmin@phishy.example\nother.test", "not_before": "2026-11-27T00:00:00"}]


def routes(req):
    host, path, q = req.headers["host"], req.url.path, dict(req.url.params)
    if host == "cloudflare-dns.com":
        t = q["type"]
        ans = {"A": [{"type": 1, "data": "93.184.215.14"}], "NS": [{"type": 2, "data": "ns1.host.example."}]}.get(t, [])
        return httpx.Response(200, json={"Status": 0, "Answer": ans})
    if host == "data.iana.org":
        return httpx.Response(200, json={"services": [[["example"], ["https://rdap.registry.example/v1/"]]]})
    if host == "rdap.registry.example" and path == "/v1/domain/phishy.example":
        return httpx.Response(200, json=RDAP)
    if host == "crt.sh":
        return httpx.Response(200, content=json.dumps(CT).encode())
    if host == "rdap.org":
        return httpx.Response(200, json={"name": "EXAMPLE-NET", "handle": "NET-1", "startAddress": "93.184.0.0",
                                         "endAddress": "93.184.255.255", "country": "US",
                                         "entities": [{"roles": ["registrant"], "vcardArray": ["vcard", [["kind", {}, "text", "org"], ["fn", {}, "text", "Example Hosting Inc"]]]}]})
    return httpx.Response(404)


@pytest.fixture
def fetcher():
    dom._bootstrap_cached.cache_clear()
    return SafeFetcher(lambda h: ["93.184.215.14"], httpx.MockTransport(routes))


def test_domain_report_and_redaction(fetcher):
    rep = dom.domain_report("https://login.phishy.example/x", fetcher, now=NOW)
    assert rep.domain == "login.phishy.example" and not rep.errors, rep.errors
    r = rep.rdap
    assert r["queried"] == "phishy.example"  # fell back to the registrable name
    assert r["registrar"] == {"name": "Example Registrar LLC", "iana_id": "9999"}
    assert r["registrant_organization"] is None  # an individual: never named
    blob = json.dumps(rep.to_dict())
    assert "Jane" not in blob and "jane@" not in blob and "5551234" not in blob
    assert r["nameservers"] == ["ns1.host.example", "ns2.host.example"]
    c = rep.certificates
    assert rep.registered_domain == "phishy.example"
    assert c["hostnames"] == ["login.phishy.example", "phishy.example"]  # email and out-of-scope name dropped
    assert c["issuers"] == {"Let's Encrypt": 2}
    assert rep.hosting[0]["organization"] == "Example Hosting Inc"
    assert any("newly registered (5 days" in s for s in rep.signals)
    assert any("no MX" in s for s in rep.signals) and any("DNSSEC" in s for s in rep.signals)


def test_errors_are_contained(fetcher):
    bad = SafeFetcher(lambda h: ["93.184.215.14"], httpx.MockTransport(lambda req: httpx.Response(503)))
    rep = dom.domain_report("example.org", bad, now=NOW)
    assert set(rep.errors) >= {"dns", "rdap", "certificates"}


def test_ipv6_hosting_path_keeps_colons():
    seen = []

    def h(req):
        seen.append(req.url.raw_path.decode())
        return httpx.Response(200, json={"name": "V6NET"})
    f = SafeFetcher(lambda h_: ["93.184.215.14"], httpx.MockTransport(h))
    assert dom.ip_network("2606:4700:10::ac42:93f3", f)["network"] == "V6NET"
    assert seen == ["/ip/2606:4700:10::ac42:93f3"]


def test_ct_retries_once_on_flaky_crtsh():
    calls = []

    def h(req):
        calls.append(1)
        return httpx.Response(404) if len(calls) == 1 else httpx.Response(200, content=json.dumps(CT).encode())
    f = SafeFetcher(lambda h_: ["93.184.215.14"], httpx.MockTransport(h))
    assert dom.ct_subdomains("phishy.example", f, retry_wait_s=0)["certificates"] == 2 and len(calls) == 2

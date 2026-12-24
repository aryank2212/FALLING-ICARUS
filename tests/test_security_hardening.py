"""Attacks on the dashboard and the node gateway that must fail (each one worked before the fix)."""

import base64
import hashlib
import json
import time
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from skywatch.agent.integrity import load_or_create_key
from skywatch.cli import main
from skywatch.dashboard.app import create_app
from skywatch.dashboard.security import AuditLog, RateLimiter
from skywatch.ingest.node_protocol import NodeGateway, NodeRejected, sign
from skywatch.ingest.replay import Session
from skywatch.models import Station
from skywatch.osint.fetch import is_public_ip

KEY = "a-long-enough-node-key"


@pytest.fixture
def world():
    return Session([Station("n1", 52.0, 5.0)], [], [], {}, "test")


@pytest.fixture
def client(world, tmp_path, monkeypatch):
    monkeypatch.setenv("SKYWATCH_NODE_KEYS", f"phone-9:{KEY}")
    monkeypatch.setenv("SKYWATCH_ENV_FILE", str(tmp_path / ".env"))
    return TestClient(create_app(world, data_dir=tmp_path, brain_kind="scripted", auth=False), raise_server_exceptions=False)


def event(node="phone-1", key=KEY, **over):
    p = {"v": 1, "node_id": node, "seq": 1, "nonce": "n1", "t": time.time(), "lat": 52.0, "lon": 5.0,
         "audio": {"duration_s": 8.0, "snr_db": 12.0, "class_probs": {"jet": 0.9, "prop": 0.1}}, **over}
    if key:
        p["sig"] = sign(p, key)
    return p


# ------------------------------------------------------------------ dashboard
def test_dns_rebinding_refused(client):
    # evil.example re-resolved to 127.0.0.1: Origin and Host agree, so a same-origin check alone passes
    h = {"Host": "evil.example:8000", "Origin": "http://evil.example:8000"}
    assert client.get("/api/state", headers=h).status_code == 421
    assert client.post("/api/settings/keys", json={"SKYWATCH_BRAIN": "auto"}, headers=h).status_code == 421
    assert client.post("/api/node/event", json=event("phone-9"), headers=h).status_code == 421
    for ok in ("127.0.0.1:8000", "localhost:8000", "[::1]:8000", "192.168.1.20:8000"):
        assert client.get("/api/version", headers={"Host": ok}).status_code == 200


def test_x_forwarded_host_is_not_trusted(client):
    h = {"Origin": "https://evil.example", "X-Forwarded-Host": "evil.example"}
    assert client.post("/api/fusion/rerun", json={}, headers=h).status_code == 403


def test_web_page_cannot_post_node_events(client):
    r = client.post("/api/node/event", json=event("phone-9"), headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and "cross-origin" in r.text


@pytest.mark.parametrize("path,size", [("/api/node/event", 200_000), ("/api/auth/login", 50_000)])
def test_oversized_public_bodies_stop_early(client, path, size):
    seen = 0

    def body():
        nonlocal seen
        for _ in range(200):
            seen += size
            yield b"x" * size

    assert client.post(path, content=body()).status_code == 413
    assert client.post(path, content=b"x" * size).status_code == 413


def test_security_headers_everywhere(client):
    for path in ("/", "/node", "/login", "/api/version", "/nope", "/static/ext/44-audit.js"):
        h = client.get(path).headers
        assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY", path
        assert "frame-ancestors 'none'" in h["content-security-policy"], path
        assert h["referrer-policy"] and h["cross-origin-opener-policy"] == "same-origin"
    assert client.get("/api/version").headers["cache-control"] == "no-store"
    assert "microphone=(self)" in client.get("/node").headers["permissions-policy"]
    assert "microphone=()" in client.get("/").headers["permissions-policy"]


class _Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.scripts, self.handlers, self.external, self._in = [], [], [], False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.handlers += [k for k in a if k.startswith("on")]          # inline handlers would be blocked
        if tag in ("script", "link") and (a.get("src") or a.get("href") or "").startswith("https:"):
            self.external.append(a)
        self._in = tag == "script" and "src" not in a

    def handle_endtag(self, tag):
        self._in = False

    def handle_data(self, data):
        if self._in:
            self.scripts.append(data)


@pytest.mark.parametrize("path", ["/", "/node", "/login"])
def test_csp_allows_exactly_the_shipped_inline_scripts(client, path):
    r = client.get(path)
    csp = r.headers["content-security-policy"]
    script_src = next(d for d in csp.split("; ") if d.startswith("script-src "))
    assert "unsafe" not in script_src
    page = _Page()
    page.feed(r.text)
    assert page.scripts and not page.handlers
    for s in page.scripts:
        assert "'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'" in script_src
    assert all("integrity" in attrs for attrs in page.external)


def test_expensive_actions_have_their_own_limit(client):
    codes = [client.post("/api/osint/link", json={}).status_code for _ in range(45)]
    assert codes[0] == 400 and codes[-1] == 429
    assert client.get("/api/version").status_code == 200


def test_rate_limiter_memory_is_bounded_and_ipv6_is_grouped():
    rl = RateLimiter(5, 0.001)
    for i in range(25_000):
        rl.allow(str(i))
    assert len(rl._b) <= 10_001
    from skywatch.dashboard.security import client_key
    assert client_key("2001:db8:1:2::1") == client_key("2001:db8:1:2:ffff::9") != client_key("2001:db8:1:3::1")
    assert client_key("::ffff:10.0.0.1") == client_key("10.0.0.1")


def test_no_auth_does_not_expose_settings_to_the_network(world, tmp_path):
    app = create_app(world, data_dir=tmp_path, brain_kind="scripted", auth=False)
    far = TestClient(app, client=("192.168.1.50", 5000))
    assert far.post("/api/settings/keys", json={"SKYWATCH_BRAIN": "scripted"}).status_code == 403


def test_crashing_request_is_still_audited(client):
    @client.app.post("/api/boom")
    def boom():
        raise RuntimeError("x")

    assert client.post("/api/boom").status_code == 500
    e = client.get("/api/audit").json()["entries"][-1]
    assert e["path"] == "/api/boom" and e["status"] == 500


@pytest.mark.parametrize("path", ["/api/fusion/rerun", "/api/feedback"])
@pytest.mark.parametrize("body", [b"{", b"[1]", b"\xff", b'{"unknown_threshold": "high"}', b'{"unknown_threshold": NaN}'])
def test_bad_json_is_a_400(client, path, body):
    assert client.post(path, content=body).status_code == 400


def test_env_file_is_private_and_names_are_audited(client, tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDNEWSAPI_KEY", "")
    assert client.post("/api/settings/keys", json={"WORLDNEWSAPI_KEY": "topsecretvalue"}).status_code == 200
    assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600
    raw = (tmp_path / "audit.jsonl").read_text()
    assert "WORLDNEWSAPI_KEY" in raw and "topsecret" not in raw


# ------------------------------------------------------------------ audit log
def _log(tmp_path, n=5):
    log = AuditLog(tmp_path / "audit.jsonl", load_or_create_key(tmp_path / "keys" / "report_signing.pem"))
    for i in range(n):
        log.append(actor="a", method="POST", path=f"/x/{i}", status=200)
    return log


def _reopen(tmp_path):
    return AuditLog(tmp_path / "audit.jsonl", load_or_create_key(tmp_path / "keys" / "report_signing.pem"))


def test_audit_truncation_and_recomputed_chain_detected(tmp_path):
    log = _log(tmp_path)
    assert log.verify()["ok"] and log.verify()["anchored"]
    p = tmp_path / "audit.jsonl"
    good = p.read_text()
    p.write_text("".join(good.splitlines(True)[:-2]))                 # drop the newest entries
    assert not _reopen(tmp_path).verify()["ok"]
    assert main(["audit", "--data-dir", str(tmp_path), "--verify"]) == 1

    p.write_text("")                                                   # rebuild a self-consistent forged chain
    forged = AuditLog(p)
    for i in range(5):
        forged.append(actor="innocent", method="GET", path=f"/x/{i}", status=200)
    assert not _reopen(tmp_path).verify()["ok"]
    r = _reopen(tmp_path)
    r.append(actor="b", path="/after")                                 # a restart must not launder it
    assert not r.verify()["ok"] and not _reopen(tmp_path).verify()["ok"]


def test_audit_survives_a_torn_last_line_and_is_private(tmp_path):
    _log(tmp_path)
    p = tmp_path / "audit.jsonl"
    assert p.stat().st_mode & 0o777 == 0o600
    with p.open("a") as f:
        f.write('{"seq": 6, "ts"')
    log = _reopen(tmp_path)                                            # used to crash the server at start
    log.append(actor="a", path="/y")
    assert not log.verify()["ok"]


def test_audit_cli_strips_terminal_escapes(tmp_path, capsys):
    _log(tmp_path, 1).append(actor="a", method="POST", path="/\x1b[2J\x1b]0;pwned\x07", status=404)
    main(["audit", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out


# ------------------------------------------------------------------ node gateway
def test_restart_does_not_reopen_the_replay_window(tmp_path):
    p = event()
    NodeGateway(keys={"phone-1": KEY}, data_dir=tmp_path).verify(p)
    with pytest.raises(NodeRejected, match="replay"):
        NodeGateway(keys={"phone-1": KEY}, data_dir=tmp_path).verify(p)


def test_replay_window_accepts_late_but_not_repeated_or_ancient():
    gw = NodeGateway(keys={"phone-1": KEY})
    for s in (100, 103, 101, 102):
        gw.verify(event(seq=s, nonce=f"n{s}"))
    for s in (100, 101, 103, 39):                                      # fresh nonces, so only seq can catch these
        with pytest.raises(NodeRejected, match="sequence"):
            gw.verify(event(seq=s, nonce=f"again{s}"))


@pytest.mark.parametrize("over", [
    {"t": float("nan")}, {"t": float("inf")}, {"t": True}, {"seq": "x"}, {"seq": None}, {"seq": -1}, {"seq": 10**40}, {"seq": 1.5},
    {"alt_m": float("nan")}, {"alt_m": "x"}, {"lat": "x"}, {"nonce": {"a": 1}}, {"node_id": ["phone-1"]},
    {"bearing_deg": float("nan")}, {"image_crop_b64": 5},
    {"audio": {"class_probs": {"jet": 1.0}, "snr_db": float("nan")}}, {"audio": {"class_probs": {"jet": 1.0}, "duration_s": "x"}},
    {"audio": {"class_probs": {"jet": 1.0}, "duration_s": 1e9}}, {"audio": {"band_db": [float("nan")] * 8}},
])
def test_malformed_signed_events_are_rejected_without_side_effects(over):
    gw = NodeGateway(keys={"phone-1": KEY})
    with pytest.raises(NodeRejected):
        gw.verify(event(**over))
    gw.verify(event())                                                 # nonce and seq were not burned


@pytest.mark.parametrize("p", [[], "x", None, 5, {"v": 1, "node_id": "phone-1", "sig": "é"}, {"v": 1, "node_id": "phone-1", "sig": 5}])
def test_garbage_payloads_are_rejected_not_crashes(p):
    with pytest.raises(NodeRejected):
        NodeGateway(keys={"phone-1": KEY}).verify(p)


def test_garbage_over_http_is_4xx(client):
    for raw in (b"\xff\xfe", b"[]", b"[" * 100_000, b"null"):
        assert client.post("/api/node/event", content=raw).status_code in (400, 403)


def test_published_placeholder_key_refused():
    with pytest.raises(NodeRejected, match="placeholder"):
        NodeGateway(keys={"phone-1": "change-me"}).verify(event(key="change-me"))


def test_stolen_key_cannot_flood():
    gw, t = NodeGateway(keys={"phone-1": KEY}, max_per_min=20), time.time()
    for s in range(20):
        gw.verify(event(seq=s, nonce=str(s), t=t), now=t)
    with pytest.raises(NodeRejected, match="too fast"):
        gw.verify(event(seq=50, nonce="z", t=t), now=t)
    gw.verify(event(seq=51, nonce="y", t=t + 61), now=t + 61)


def test_rejection_log_is_bounded():
    gw = NodeGateway(keys={})
    for _ in range(3000):
        with pytest.raises(NodeRejected):
            gw.verify({})
    assert len(gw.log) <= 1000


def test_key_rotation_grace_and_revocation(tmp_path, capsys):
    from skywatch.ingest.node_keys import NodeRegistry
    d = ["--data-dir", str(tmp_path)]
    assert main(["nodes", "add", "phone-1", "--lat", "52.0", "--lon", "5.0", *d]) == 0
    reg = NodeRegistry(tmp_path / "keys" / "node_keys.json")
    old = reg.active_keys("phone-1")[0]
    assert old in capsys.readouterr().out and (tmp_path / "keys" / "node_keys.json").stat().st_mode & 0o777 == 0o600
    gw, now = NodeGateway(keys={"phone-1": KEY}, data_dir=tmp_path), time.time()
    gw.verify(event(key=old), now)
    with pytest.raises(NodeRejected, match="signature"):               # the key file replaces the env key
        gw.verify(event(key=KEY, seq=2, nonce="n2"), now)

    assert main(["nodes", "rotate", "phone-1", "--grace-hours", "1", *d]) == 0       # no server restart
    new = reg.active_keys("phone-1")[0]
    assert new != old
    gw.verify(event(key=old, seq=3, nonce="n3"), now)
    gw.verify(event(key=new, seq=1, nonce="n4"), now)                  # sequence restarts with a new key
    later = now + 3700
    assert not gw.authentic(event(key=old, seq=5, nonce="n5", t=later), later)
    with pytest.raises(NodeRejected, match="signature"):
        gw.verify(event(key=old, seq=5, nonce="n5", t=later), later)

    capsys.readouterr()
    assert main(["nodes", "list", *d]) == 0
    assert new not in capsys.readouterr().out                          # listing never prints secrets
    assert main(["nodes", "revoke", "phone-1", *d]) == 0
    with pytest.raises(NodeRejected, match="revoked"):
        gw.verify(event(key=new, seq=9, nonce="n9"), now)


def test_pinned_position_stops_first_use_spoofing(tmp_path):
    main(["nodes", "add", "phone-1", "--lat", "52.0", "--lon", "5.0", "--key", KEY, "--data-dir", str(tmp_path)])
    with pytest.raises(NodeRejected, match="moved"):
        NodeGateway(data_dir=tmp_path).verify(event(lat=48.0))


def test_damaged_key_file_fails_closed(tmp_path):
    main(["nodes", "add", "phone-1", "--key", KEY, "--data-dir", str(tmp_path)])
    gw = NodeGateway(keys={"phone-1": KEY}, data_dir=tmp_path)
    (tmp_path / "keys" / "node_keys.json").write_text("{ broken")
    with pytest.raises(NodeRejected, match="key file"):
        gw.verify(event())
    before = (tmp_path / "keys" / "node_keys.json").read_text()
    assert main(["nodes", "add", "phone-2", "--data-dir", str(tmp_path)]) == 2      # never overwrites it
    assert (tmp_path / "keys" / "node_keys.json").read_text() == before


# ------------------------------------------------------------------ SSRF guard
@pytest.mark.parametrize("ip", ["64:ff9b::7f00:1", "64:ff9b::a9fe:a9fe", "2002:7f00:1::1", "2002:c0a8:101::", "::ffff:10.0.0.1", "::7f00:1"])
def test_ipv6_forms_that_embed_a_private_ipv4_are_not_public(ip):
    assert not is_public_ip(ip)


def test_ordinary_addresses_stay_public():
    assert is_public_ip("2606:4700:4700::1111") and is_public_ip("1.1.1.1")


def test_only_known_modules_touch_the_network():
    """New code that opens connections must go through SafeFetcher; extend this list only after review."""
    import ast
    from pathlib import Path

    import skywatch
    root = Path(skywatch.__file__).parent
    allowed = {"alerts.py", "agent/brain.py", "agent/tools/base.py", "agent/tools/web.py", "ingest/adsb.py", "osint/infra.py", "osint/fetch.py",
               "eval/vision_eval.py"}   # started by hand; two fixed https hosts, no redirects
    net = {"httpx", "requests", "aiohttp", "urllib3", "socket", "ssl", "http.client", "urllib.request", "ftplib", "smtplib"}
    found = set()
    for f in root.rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else (
                [n.module, *(f"{n.module}.{a.name}" for a in n.names)] if isinstance(n, ast.ImportFrom) and n.module and not n.level else [])
            if net & set(mods):
                found.add(f.relative_to(root).as_posix())
    assert found <= allowed, f"unreviewed network access in {sorted(found - allowed)}"


def test_registry_file_shape(tmp_path):
    main(["nodes", "add", "phone-1", "--key", KEY, "--data-dir", str(tmp_path)])
    assert json.loads((tmp_path / "keys" / "node_keys.json").read_text())["version"] == 1

"""Alert webhooks (#47): tell a human when a high-priority incident needs review.

An alert says "look at this", never "do something about it": it carries the incident id, the
acoustic class, priority, nodes and time, plus a link to the dashboard, and the words
"needs human review". By default it carries no coordinates (an ntfy topic is readable by anyone
who guesses its name); set ``SKYWATCH_ALERT_INCLUDE_LOCATION=1`` to add the approximate area.

In live mode it also says once when the ADS-B feed has been gone for a while, and once when it is back:
without the feed nothing can be called unidentified, so silence would look like quiet skies.

Channels are secrets and come from the environment or .env (all optional, nothing is sent when unset):

    SKYWATCH_ALERT_NTFY            https://ntfy.sh/<your-topic>  (or your own ntfy server)
    SKYWATCH_ALERT_NTFY_TOKEN      access token for a protected ntfy topic
    SKYWATCH_ALERT_SLACK           https://hooks.slack.com/services/...
    SKYWATCH_ALERT_DISCORD         https://discord.com/api/webhooks/...
    SKYWATCH_ALERT_WEBHOOK         any https address: gets the alert as JSON (see docs/deployment.md)
    SKYWATCH_ALERT_WEBHOOK_SECRET  signs that JSON: X-Skywatch-Signature: sha256=<HMAC-SHA256 of the body>

The rest can also be set in skywatch.toml, section [alerts]:

    SKYWATCH_ALERT_MIN_PRIORITY    0.6     incidents below this never alert
    SKYWATCH_ALERT_MAX_PER_HOUR    10      hard cap across all channels
    SKYWATCH_ALERT_DASHBOARD_URL   base URL for links in alerts
    SKYWATCH_ALERT_FEED_DOWN_MIN   15      minutes without ADS-B before saying so; 0 = never
    SKYWATCH_ALERT_REPLAY          1 = also alert for replayed scenarios/sessions (default: live only)
    SKYWATCH_ALERT_ALLOW_PRIVATE   1 = allow a webhook on a private address (self-hosted ntfy on the LAN)

Webhook URLs must be https, and unless allowed explicitly must resolve to public addresses
(the same SSRF guard as the OSINT fetcher). Redirects are not followed. Every send is logged to
``<data_dir>/alerts.jsonl`` with its outcome, never with the webhook URL (it is a secret).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from . import metrics
from .jsonl import append_jsonl, read_jsonl
from .log import get_logger
from .osint.fetch import FetchBlocked, check_url

log = get_logger("alerts")
MAX_ATTEMPTS = 10
FEED_DOWN, FEED_UP = "feed_down", "feed_up"


@dataclass
class AlertConfig:
    ntfy: str | None = None
    slack: str | None = None
    discord: str | None = None
    webhook: str | None = None
    ntfy_token: str | None = None
    webhook_secret: str | None = None
    min_priority: float = 0.6
    max_per_hour: int = 10
    dashboard_url: str | None = None
    include_location: bool = False
    replay: bool = False
    allow_private: bool = False
    feed_down_min: float = 15.0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> AlertConfig:
        e = os.environ if env is None else env

        def f(k: str, d: float) -> float:
            try:
                return float(e.get(k) or d)
            except ValueError:
                return d
        return cls(ntfy=e.get("SKYWATCH_ALERT_NTFY") or None, slack=e.get("SKYWATCH_ALERT_SLACK") or None,
                   discord=e.get("SKYWATCH_ALERT_DISCORD") or None, webhook=e.get("SKYWATCH_ALERT_WEBHOOK") or None,
                   ntfy_token=e.get("SKYWATCH_ALERT_NTFY_TOKEN") or None,
                   webhook_secret=e.get("SKYWATCH_ALERT_WEBHOOK_SECRET") or None,
                   min_priority=f("SKYWATCH_ALERT_MIN_PRIORITY", 0.6), max_per_hour=int(f("SKYWATCH_ALERT_MAX_PER_HOUR", 10)),
                   dashboard_url=e.get("SKYWATCH_ALERT_DASHBOARD_URL") or None,
                   include_location=e.get("SKYWATCH_ALERT_INCLUDE_LOCATION") == "1",
                   replay=e.get("SKYWATCH_ALERT_REPLAY") == "1", allow_private=e.get("SKYWATCH_ALERT_ALLOW_PRIVATE") == "1",
                   feed_down_min=f("SKYWATCH_ALERT_FEED_DOWN_MIN", 15.0))

    @property
    def channels(self) -> list[str]:
        return [n for n in ("ntfy", "slack", "discord", "webhook") if getattr(self, n)]


def _vet(url: str, allow_private: bool) -> None:
    u = urlsplit(url)
    if u.scheme != "https":
        raise FetchBlocked("webhook URLs must be https")
    if not allow_private:
        check_url(url)


def _slack_text(s: str) -> str:
    """Node names come from outside: they must not become Slack links or mentions."""
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def format_alert(inc: Any, cfg: AlertConfig, test: bool = False) -> dict[str, str]:
    when = dt.datetime.fromtimestamp(inc.t_first, dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
    title = ("TEST: " if test else "") + f"SKYWATCH {inc.incident_id}: unidentified {inc.acoustic_class}"
    lines = [f"Priority {inc.priority:.2f}, p(unknown) {inc.max_p_unknown:.2f}"
             + (", corroborated by several nodes" if inc.corroborated else ""),
             f"Heard {when} by {', '.join(inc.node_ids)}"]
    if cfg.include_location:
        lines.append(f"Approx. area {inc.lat:.2f}, {inc.lon:.2f} (centroid of the detecting nodes)")
    lines.append("Needs human review. SKYWATCH observes only: confirm or reject in the dashboard.")
    link = f"{cfg.dashboard_url.rstrip('/')}/#incident={inc.incident_id}" if cfg.dashboard_url else ""
    return {"title": title, "body": "\n".join(lines), "link": link,
            "priority": "high" if inc.priority >= 0.8 else "default"}


@dataclass
class Alerter:
    cfg: AlertConfig
    log_path: Path
    transport: httpx.BaseTransport | None = None
    sent: set[str] = field(default_factory=set)
    _times: deque[float] = field(default_factory=deque)
    _failed: dict[str, tuple[Any, int, float]] = field(default_factory=dict)   # anchor -> (incident, attempts, retry at)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    feed_down: bool = False                                     # the feed outage has been reported
    _outbox: list[dict[str, Any]] = field(default_factory=list)   # feed notices not delivered yet
    _busy: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        for e in read_jsonl(self.log_path):   # never alert twice for one incident or outage, across restarts too
            if e.get("ok") and e.get("anchor"):
                self.sent.add(e["anchor"])
            if e.get("ok") and e.get("notice") in (FEED_DOWN, FEED_UP):
                self.feed_down = e["notice"] == FEED_DOWN

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.channels)

    def _log(self, **e: Any) -> None:
        append_jsonl(self.log_path, {"at": round(time.time(), 3), **e})

    def _request(self, channel: str, msg: dict[str, Any]) -> dict[str, Any]:
        """Keyword arguments for ``httpx.Client.post``."""
        link = msg["link"]
        if channel == "ntfy":
            headers = {"Title": msg["title"].encode("ascii", "replace").decode(), "Priority": msg["priority"], "Tags": "eyes"}
            if link:
                headers["Click"] = link
            if self.cfg.ntfy_token:
                headers["Authorization"] = f"Bearer {self.cfg.ntfy_token}"
            return {"content": msg["body"].encode(), "headers": headers}
        if channel == "slack":
            text = f"*{_slack_text(msg['title'])}*\n{_slack_text(msg['body'])}"
            return {"json": {"text": text + (f"\n<{link}|Open in dashboard>" if link else "")}}
        if channel == "discord":
            text = f"**{msg['title']}**\n{msg['body']}" + (f"\n{link}" if link else "")
            return {"json": {"content": text[:2000], "allowed_mentions": {"parse": []}}}
        body = json.dumps(msg).encode()
        headers = {"Content-Type": "application/json"}
        if self.cfg.webhook_secret:
            headers["X-Skywatch-Signature"] = "sha256=" + hmac.new(self.cfg.webhook_secret.encode(), body, hashlib.sha256).hexdigest()
        return {"content": body, "headers": headers}

    def _post(self, channel: str, msg: dict[str, Any]) -> tuple[bool, str]:
        url = getattr(self.cfg, channel)
        try:
            _vet(url, self.cfg.allow_private)
            with httpx.Client(timeout=10.0, follow_redirects=False, transport=self.transport) as c:
                r = c.post(url, **self._request(channel, msg))
            return r.status_code < 300, f"HTTP {r.status_code}"
        except (FetchBlocked, httpx.HTTPError, httpx.InvalidURL) as e:
            return False, f"{type(e).__name__}: {e}".replace(url, "<webhook>")

    def _send(self, msg: dict[str, Any], **entry: Any) -> dict[str, Any]:
        """One message to every channel. ``entry`` goes to alerts.jsonl with the outcome."""
        results = {ch: self._post(ch, msg) for ch in self.cfg.channels}
        ok = any(r[0] for r in results.values())
        for ch, (good, why) in results.items():
            metrics.ALERTS.inc(channel=ch, result="sent" if good else "failed")
            if not good:
                log.warning("alert not delivered", extra={"channel": ch, "reason": why, **entry})
        out = {k: v[1] for k, v in results.items()}
        self._log(**entry, ok=ok, channels=out)
        return {"ok": ok, "channels": out, "message": msg}

    def send(self, inc: Any, test: bool = False) -> dict[str, Any]:
        msg = {**format_alert(inc, self.cfg, test), "kind": "test" if test else "incident", "incident_id": inc.incident_id}
        return self._send(msg, anchor=None if test else inc.event_ids[0], incident_id=inc.incident_id, test=test)

    def send_test(self) -> dict[str, Any]:
        """A test message that needs no incident (`skywatch alerts test`)."""
        msg = {"kind": "test", "title": "TEST: SKYWATCH alerts work", "priority": "default", "link": self.cfg.dashboard_url or "",
               "body": "This is what an alert channel looks like. Nothing was detected."}
        return self._send(msg, test=True)

    def watch_feed(self, silent_s: float, receiving: bool) -> str | None:
        """Tell the outside world once that ADS-B is gone, and once that it is back. ``silent_s`` is the time since
        the last good poll or the start of the server. Returns the notice this call queued."""
        limit = self.cfg.feed_down_min * 60
        if not self.enabled or limit <= 0 or not (receiving if self.feed_down else silent_s >= limit):
            return None
        self.feed_down = not self.feed_down
        if self.feed_down:
            title = "SKYWATCH: no aircraft data"
            body = (f"No usable ADS-B for {silent_s / 60:.0f} minutes. Until it is back, sounds are recorded but nothing is "
                    "reported as unidentified.")
        else:
            title, body = "SKYWATCH: aircraft data is back", "ADS-B is being received again. Detection works normally."
        kind = FEED_DOWN if self.feed_down else FEED_UP
        with self._lock:   # an outage and its end that were both undeliverable cancel out
            if self._outbox and self._outbox[-1]["kind"] != kind:
                self._outbox.pop()
            else:
                self._outbox.append({"kind": kind, "title": title, "body": body, "link": self.cfg.dashboard_url or "",
                                     "priority": "default", "attempts": 0, "retry_at": 0.0})
        return kind

    def flush_notices(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            due = [n for n in self._outbox if n["retry_at"] <= now]
        for n in due:
            msg = {k: v for k, v in n.items() if k not in ("attempts", "retry_at")}
            n["attempts"] += 1
            n["retry_at"] = now + min(3600.0, 60.0 * 2 ** (n["attempts"] - 1))
            if self._send(msg, notice=n["kind"])["ok"] or n["attempts"] >= MAX_ATTEMPTS:
                with self._lock:
                    if n in self._outbox:
                        self._outbox.remove(n)

    def follow_up(self) -> None:
        """Send again what failed before, in a thread of its own: a webhook that hangs must not hold up detection."""
        now = time.time()
        with self._lock:
            waiting = any(v[2] <= now for v in self._failed.values()) or any(n["retry_at"] <= now for n in self._outbox)
        if not waiting or not self._busy.acquire(blocking=False):
            return

        def run() -> None:
            try:
                self.retry_failed()
                self.flush_notices()
            finally:
                self._busy.release()
        threading.Thread(target=run, daemon=True, name="skywatch-alerts").start()

    def due(self, incidents: list[Any], live: bool) -> list[Any]:
        """Incidents that should alert now, respecting priority, status, de-duplication and the hourly cap."""
        if not self.enabled or not (live or self.cfg.replay):
            return []
        now = time.time()
        out = []
        with self._lock:
            while self._times and now - self._times[0] > 3600:
                self._times.popleft()
            for inc in sorted(incidents, key=lambda i: -i.priority):
                anchor = inc.event_ids[0]
                if inc.status != "open" or inc.priority < self.cfg.min_priority or anchor in self.sent:
                    continue
                if len(self._times) >= self.cfg.max_per_hour:
                    break
                self.sent.add(anchor)
                self._times.append(now)
                out.append(inc)
        return out

    def _deliver(self, inc: Any, attempts: int = 1) -> None:
        if self.send(inc)["ok"]:
            return
        with self._lock:
            if attempts < MAX_ATTEMPTS:
                self._failed[inc.event_ids[0]] = (inc, attempts, time.time() + min(3600.0, 60.0 * 2 ** (attempts - 1)))

    def retry_failed(self, now: float | None = None) -> int:
        """Send again what no channel accepted: after 1 min, then doubling up to 1 h, 10 attempts in all."""
        now = time.time() if now is None else now
        with self._lock:
            due = [(a, *v) for a, v in self._failed.items() if v[2] <= now]
            for a, *_ in due:
                del self._failed[a]
        for _, inc, attempts, _ in due:
            if inc.status == "open":   # an analyst has dealt with it since
                self._deliver(inc, attempts + 1)
        return len(due)

    def consider(self, incidents: list[Any], live: bool, background: bool = True) -> list[str]:
        due = self.due(incidents, live)
        if due:
            def run() -> None:
                for inc in due:
                    self._deliver(inc)
            if background:
                threading.Thread(target=run, daemon=True).start()
            else:
                run()
        return [i.incident_id for i in due]

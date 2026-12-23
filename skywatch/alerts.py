"""Alert webhooks (#47): tell a human when a high-priority incident needs review.

An alert says "look at this", never "do something about it": it carries the incident id, the
acoustic class, priority, nodes and time, plus a link to the dashboard, and the words
"needs human review". By default it carries no coordinates (an ntfy topic is readable by anyone
who guesses its name); set ``SKYWATCH_ALERT_INCLUDE_LOCATION=1`` to add the approximate area.

Configured by environment (all optional, nothing is sent when unset):

    SKYWATCH_ALERT_NTFY            https://ntfy.sh/<your-topic>  (or your own ntfy server)
    SKYWATCH_ALERT_SLACK           https://hooks.slack.com/services/...
    SKYWATCH_ALERT_MIN_PRIORITY    0.6     incidents below this never alert
    SKYWATCH_ALERT_MAX_PER_HOUR    10      hard cap across all channels
    SKYWATCH_ALERT_DASHBOARD_URL   base URL for links in alerts
    SKYWATCH_ALERT_REPLAY          1 = also alert for replayed scenarios/sessions (default: live only)
    SKYWATCH_ALERT_ALLOW_PRIVATE   1 = allow a webhook on a private address (self-hosted ntfy on the LAN)

Webhook URLs must be https, and unless allowed explicitly must resolve to public addresses
(the same SSRF guard as the OSINT fetcher). Redirects are not followed. Every send is logged to
``<data_dir>/alerts.jsonl`` with its outcome, never with the webhook URL (it is a secret).
"""

from __future__ import annotations

import datetime as dt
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

from .osint.fetch import FetchBlocked, check_url

MAX_ATTEMPTS = 10


@dataclass
class AlertConfig:
    ntfy: str | None = None
    slack: str | None = None
    min_priority: float = 0.6
    max_per_hour: int = 10
    dashboard_url: str | None = None
    include_location: bool = False
    replay: bool = False
    allow_private: bool = False

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> AlertConfig:
        e = os.environ if env is None else env

        def f(k: str, d: float) -> float:
            try:
                return float(e.get(k, d))
            except ValueError:
                return d
        return cls(ntfy=e.get("SKYWATCH_ALERT_NTFY") or None, slack=e.get("SKYWATCH_ALERT_SLACK") or None,
                   min_priority=f("SKYWATCH_ALERT_MIN_PRIORITY", 0.6), max_per_hour=int(f("SKYWATCH_ALERT_MAX_PER_HOUR", 10)),
                   dashboard_url=e.get("SKYWATCH_ALERT_DASHBOARD_URL") or None,
                   include_location=e.get("SKYWATCH_ALERT_INCLUDE_LOCATION") == "1",
                   replay=e.get("SKYWATCH_ALERT_REPLAY") == "1", allow_private=e.get("SKYWATCH_ALERT_ALLOW_PRIVATE") == "1")

    @property
    def channels(self) -> list[str]:
        return [n for n, u in (("ntfy", self.ntfy), ("slack", self.slack)) if u]


def _vet(url: str, allow_private: bool) -> None:
    u = urlsplit(url)
    if u.scheme != "https":
        raise FetchBlocked("webhook URLs must be https")
    if not allow_private:
        check_url(url)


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

    def __post_init__(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.log_path.exists():  # never alert twice for one incident, across restarts too
            for line in self.log_path.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    if e.get("ok") and e.get("anchor"):
                        self.sent.add(e["anchor"])

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.channels)

    def _log(self, **e: Any) -> None:
        with self.log_path.open("a") as f:
            f.write(json.dumps({"at": round(time.time(), 3), **e}) + "\n")

    def _post(self, channel: str, msg: dict[str, str]) -> tuple[bool, str]:
        url = self.cfg.ntfy if channel == "ntfy" else self.cfg.slack
        assert url
        try:
            _vet(url, self.cfg.allow_private)
            with httpx.Client(timeout=10.0, follow_redirects=False, transport=self.transport) as c:
                if channel == "ntfy":
                    headers = {"Title": msg["title"].encode("ascii", "replace").decode(), "Priority": msg["priority"],
                               "Tags": "eyes"}
                    if msg["link"]:
                        headers["Click"] = msg["link"]
                    r = c.post(url, content=msg["body"].encode(), headers=headers)
                else:
                    text = f"*{msg['title']}*\n{msg['body']}" + (f"\n<{msg['link']}|Open in dashboard>" if msg["link"] else "")
                    r = c.post(url, json={"text": text})
            return r.status_code < 300, f"HTTP {r.status_code}"
        except (FetchBlocked, httpx.HTTPError) as e:
            return False, f"{type(e).__name__}: {e}"

    def send(self, inc: Any, test: bool = False) -> dict[str, Any]:
        msg = format_alert(inc, self.cfg, test)
        results = {ch: self._post(ch, msg) for ch in self.cfg.channels}
        ok = any(r[0] for r in results.values())
        self._log(anchor=None if test else inc.event_ids[0], incident_id=inc.incident_id, test=test, ok=ok,
                  channels={k: v[1] for k, v in results.items()})
        return {"ok": ok, "channels": {k: v[1] for k, v in results.items()}, "message": msg}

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

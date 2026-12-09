"""Web archive OSINT (Internet Archive Wayback Machine).

* closest snapshot to a date (did this page exist, and what did it say, at time T?)
* content timeline from the CDX index: first/last seen (exact), content versions
  (consecutive captures collapsed by digest), version changes per year, status codes

We never submit pages to the archive automatically (that is an outward action);
the report includes a "save now" link for the analyst to use if they choose.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import quote

from .fetch import FetchBlocked, SafeFetcher

_TS = re.compile(r"^\d{4}(\d{2}){0,5}$")


def _ts_to_iso(ts: str) -> str:
    ts = (ts + "00000000000000")[:14]
    return dt.datetime.strptime(ts, "%Y%m%d%H%M%S").replace(tzinfo=dt.UTC).isoformat()


def _target(url: str) -> str:
    u = url.strip()
    if not u or len(u) > 2000 or any(c.isspace() for c in u):
        raise ValueError("invalid URL")
    if u.lower().startswith(("javascript:", "data:", "file:")):
        raise ValueError("unsupported scheme")
    return u


@dataclass
class ArchiveReport:
    url: str
    closest: dict[str, Any] | None = None
    timeline: dict[str, Any] = field(default_factory=dict)
    save_now_url: str = ""
    errors: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def closest_snapshot(url: str, f: SafeFetcher, when: str | None = None) -> dict[str, Any] | None:
    q = f"https://archive.org/wayback/available?url={quote(_target(url), safe='')}"
    if when:
        if not _TS.match(when):
            raise ValueError("timestamp must be YYYY[MM[DD[hh[mm[ss]]]]]")
        q += f"&timestamp={when}"
    r = f.get(q, accept="application/json")
    if r.status != 200:
        raise LookupError(f"wayback availability HTTP {r.status}")
    c = (json.loads(r.body).get("archived_snapshots") or {}).get("closest")
    if not c or not c.get("available"):
        return None
    return {"snapshot_url": c["url"].replace("http://", "https://", 1), "timestamp": c["timestamp"],
            "captured_utc": _ts_to_iso(c["timestamp"]), "status": c.get("status")}


def _cdx(f: SafeFetcher, url: str, extra: str) -> list[list[str]]:
    q = (f"https://web.archive.org/cdx/search/cdx?url={quote(_target(url), safe='')}&output=json"
         f"&fl=timestamp,statuscode,digest,mimetype{extra}")
    r = f.with_timeout(max(f.timeout_s, 30.0)).get(q, accept="application/json")
    if r.status != 200:
        raise LookupError(f"wayback CDX HTTP {r.status}")
    rows = json.loads(r.body) if r.body.strip() else []
    return rows[1:] if rows and rows[0] and rows[0][0] == "timestamp" else rows


def timeline(url: str, f: SafeFetcher, limit: int = 2000) -> dict[str, Any]:
    """Content-version timeline. Rows are collapsed by digest (one row per content change),
    and the newest capture is fetched separately, so 'last seen' is exact even for pages
    with far more captures than the row limit."""
    versions = _cdx(f, url, f"&collapse=digest&limit={int(limit)}")
    if not versions:
        return {"content_versions": 0}
    newest = _cdx(f, url, "&limit=-1")
    first_ts = versions[0][0]
    last_ts = max(newest[-1][0], versions[-1][0]) if newest else versions[-1][0]
    return {
        "first_seen_utc": _ts_to_iso(first_ts), "last_seen_utc": _ts_to_iso(last_ts),
        "content_versions": len(versions), "versions_truncated_at_limit": len(versions) >= limit,
        "recent_versions": [{"captured_utc": _ts_to_iso(v[0]), "status": v[1]} for v in versions[-10:]],
        "version_changes_per_year": dict(sorted(Counter(v[0][:4] for v in versions).items())),
        "status_codes_across_versions": dict(Counter(v[1] for v in versions).most_common(6)),
    }


def archive_report(url: str, f: SafeFetcher | None = None, when: str | None = None, with_timeline: bool = True) -> ArchiveReport:
    f = f or SafeFetcher()
    t = _target(url)
    rep = ArchiveReport(url=t, save_now_url=f"https://web.archive.org/save/{t}")
    errs = (LookupError, FetchBlocked, ValueError, KeyError, IndexError)
    try:
        rep.closest = closest_snapshot(t, f, when)
    except errs as e:
        rep.errors["closest"] = f"{type(e).__name__}: {str(e)[:200]}"
    if with_timeline:
        try:
            rep.timeline = timeline(t, f)
        except errs as e:
            rep.errors["timeline"] = f"{type(e).__name__}: {str(e)[:200]}"
    return rep

"""Counters and histograms in the Prometheus text format, without a dependency.

Code that sees something happen counts it here; values that can simply be looked up (queue length, disk
space) are read when Prometheus asks, in dashboard/routes/ops.py. Label values must come from a small fixed
set: never an incident id, a path or anything else a client can choose.
"""

from __future__ import annotations

import threading
from bisect import bisect_left
from typing import Any

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
Labels = tuple[tuple[str, str], ...]


def _esc(v: Any) -> str:
    return str(v).replace("\\", r"\\").replace("\n", r"\n").replace('"', r"\"")


def _labels(ls: Labels) -> str:
    return "{" + ",".join(f'{k}="{_esc(v)}"' for k, v in ls) + "}" if ls else ""


def sample(name: str, value: float, **labels: Any) -> str:
    return f"{name}{_labels(tuple(labels.items()))} {value:.10g}"


def family(name: str, kind: str, help_: str, samples: list[str]) -> str:
    return f"# HELP {name} {help_}\n# TYPE {name} {kind}\n" + "".join(s + "\n" for s in samples)


class Counter:
    def __init__(self, name: str, help_: str):
        self.name, self.help = name, help_
        self._v: dict[Labels, float] = {}
        self._lock = threading.Lock()
        REGISTRY.append(self)

    def inc(self, by: float = 1, **labels: Any) -> None:
        k = tuple((a, str(b)) for a, b in labels.items())
        with self._lock:
            self._v[k] = self._v.get(k, 0) + by

    def value(self, **labels: Any) -> float:
        return self._v.get(tuple((a, str(b)) for a, b in labels.items()), 0)

    def render(self) -> str:
        with self._lock:
            items = sorted(self._v.items())
        return family(self.name, "counter", self.help, [sample(self.name, v, **dict(k)) for k, v in items])


class Histogram:
    def __init__(self, name: str, help_: str, buckets: tuple[float, ...] = BUCKETS):
        self.name, self.help, self.buckets = name, help_, buckets
        self._v: dict[Labels, tuple[list[int], list[float]]] = {}   # labels -> (count per bucket, [sum])
        self._lock = threading.Lock()
        REGISTRY.append(self)

    def observe(self, x: float, **labels: Any) -> None:
        k = tuple((a, str(b)) for a, b in labels.items())
        with self._lock:
            counts, total = self._v.setdefault(k, ([0] * (len(self.buckets) + 1), [0.0]))
            counts[bisect_left(self.buckets, x)] += 1
            total[0] += x

    def render(self) -> str:
        out = []
        with self._lock:
            items = sorted((k, list(c), t[0]) for k, (c, t) in self._v.items())
        for k, counts, total in items:
            ls, n = dict(k), 0
            for le, c in zip((*(f"{b:g}" for b in self.buckets), "+Inf"), counts):
                n += c
                out.append(sample(f"{self.name}_bucket", n, **ls, le=le))
            out += [sample(f"{self.name}_sum", total, **ls), sample(f"{self.name}_count", n, **ls)]
        return family(self.name, "histogram", self.help, out)


REGISTRY: list[Counter | Histogram] = []

HTTP = Histogram("skywatch_http_request_duration_seconds", "HTTP requests by route template and status")
EVENTS = Counter("skywatch_events_decided_total", "Final decisions on node events in live mode, by outcome")
INCIDENTS = Counter("skywatch_incidents_opened_total", "Incidents opened in live mode, by acoustic class")
POLLS = Counter("skywatch_adsb_polls_total", "ADS-B polls by provider and result")
POLL_SECONDS = Histogram("skywatch_adsb_poll_duration_seconds", "Time an ADS-B provider took to answer or fail")
ALERTS = Counter("skywatch_alerts_total", "Alert deliveries by channel and result")
JOBS = Counter("skywatch_investigations_total", "Finished investigations by source and result")
JOB_SECONDS = Histogram("skywatch_investigation_duration_seconds", "Run time of one investigation",
                        (0.1, 0.5, 1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0))
ERRORS = Counter("skywatch_errors_total", "Errors caught by a background worker, by part")


def render() -> str:
    return "".join(m.render() for m in REGISTRY)

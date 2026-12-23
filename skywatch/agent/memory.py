"""Claim graph: the agent's memory.

Nodes are Sources (every tool call, logged verbatim with args and timestamp)
and Claims (statements the agent makes, each citing >=1 source). Claims link
to hypotheses with a relation (supports / contradicts). A claim cannot enter
the graph without existing sources, which is how "no uncited claims" is
enforced structurally rather than by asking nicely.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .integrity import GENESIS, source_hash

# Source reliability grades (adapted from the Admiralty scale, reliability axis only)
GRADES = {
    "A": "deterministic computation over logged data",
    "B": "authoritative public dataset or model (registry, weather reanalysis)",
    "C": "cooperative or crowdsourced data that can be wrong or spoofed (ADS-B, OSM)",
    "D": "unverified sensor input (a node could be faulty or spoofed)",
    "E": "context only, not evidence (links for human review)",
}


@dataclass
class Source:
    source_id: str
    tool: str
    args: dict[str, Any]
    grade: str
    timestamp: float
    data: Any
    origin: str = ""           # URL or 'local:<table>'; where the data came from
    injection_suspected: bool = False
    prev_hash: str = ""        # hash of the previous source (chain of custody)
    hash: str = ""             # sha256 over this source's fields + prev_hash

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Claim:
    claim_id: str
    text: str
    source_ids: list[str]
    confidence: float
    timestamp: float
    hypothesis: str | None = None
    relation: str | None = None  # supports | contradicts | None


@dataclass
class ClaimGraph:
    sources: dict[str, Source] = field(default_factory=dict)
    claims: dict[str, Claim] = field(default_factory=dict)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    head: str = GENESIS  # hash of the most recent source (evidence chain head)

    def add_source(self, tool: str, args: dict[str, Any], data: Any, grade: str, origin: str = "",
                   injection_suspected: bool = False) -> Source:
        for old in self.sources.values():
            # a repeated call (also one that only spells out a default) is not new evidence and must not
            # look like a second source
            if (old.tool, old.grade, old.origin) == (tool, grade, origin) and old.data == data \
                    and all(old.args[k] == args[k] for k in old.args.keys() & args.keys()) \
                    and (old.args.keys() <= args.keys() or args.keys() <= old.args.keys()):
                return old
        sid = f"S{len(self.sources) + 1}"
        s = Source(sid, tool, args, grade, time.time(), data, origin, injection_suspected, prev_hash=self.head)
        s.hash = source_hash(s.to_dict())
        self.head = s.hash
        self.sources[sid] = s
        return s

    def add_claim(self, text: str, source_ids: list[str], confidence: float,
                  hypothesis: str | None = None, relation: str | None = None) -> Claim | None:
        valid = [s for s in source_ids if s in self.sources]
        if not text.strip() or not valid:
            self.rejected.append({"text": text, "source_ids": source_ids,
                                  "reason": "no valid citation" if text.strip() else "empty"})
            return None
        cid = f"C{len(self.claims) + 1}"
        c = Claim(cid, text.strip(), valid, max(0.0, min(1.0, float(confidence))), time.time(), hypothesis, relation)
        self.claims[cid] = c
        return c

    def to_dict(self) -> dict[str, Any]:
        return {"sources": {k: v.to_dict() for k, v in self.sources.items()},
                "claims": {k: asdict(v) for k, v in self.claims.items()},
                "rejected": self.rejected}

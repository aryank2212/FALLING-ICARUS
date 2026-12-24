"""Citation grounding: does the cited source contain what the claim says?

``report.py`` guarantees that every claim cites a source that exists. That is not enough: a model can
cite S3 for a number S3 never contained. This module pulls the checkable parts out of a claim
(aircraft addresses, event and node ids, numbers, clock times) and looks for them in the cited data.

It is a lexical check. It proves that the figures were really in the source, not that the sentence
draws the right conclusion from them, and a claim without any figure or id is "uncheckable".
"""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any

_ICAO = re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{6}\b", re.IGNORECASE)
_NODE = re.compile(r"\b(?:node|phone|esp32)-\w+(?:-\d+)?\b", re.IGNORECASE)
_CLOCK = re.compile(r"\b([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\b")
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?(?![\w-]*\d)", re.IGNORECASE)
_NUM_IN_DATA = re.compile(r"-?\d+(?:\.\d+)?")
_SOURCE_ID = re.compile(r"\bS\d+\b")


def _flatten(x: Any, nums: list[float], texts: list[str]) -> None:
    if isinstance(x, bool) or x is None:
        return
    if isinstance(x, (int, float)):
        if math.isfinite(x):
            nums.append(float(x))
    elif isinstance(x, str):
        texts.append(x.casefold())
        if len(x) < 2000:
            nums += [float(n) for n in _NUM_IN_DATA.findall(x)]
    elif isinstance(x, dict):
        for k, v in x.items():
            texts.append(str(k).casefold())
            _flatten(v, nums, texts)
    elif isinstance(x, (list, tuple)):
        nums.append(float(len(x)))   # "3 flags" is a count over the data
        for v in x:
            _flatten(v, nums, texts)


class SourceIndex:
    """Numbers and text of one source (its arguments count: a window or radius is part of the evidence)."""

    def __init__(self, source: Any):
        self.nums: list[float] = []
        texts: list[str] = []
        _flatten({"args": source.args, "data": source.data}, self.nums, texts)
        self.text = "\n".join(texts)
        self.clocks = {dt.datetime.fromtimestamp(n, dt.UTC).strftime("%H:%M:%S") for n in self.nums if 1e9 < n < 4e9}

    def has_id(self, ident: str) -> bool:
        return re.search(rf"(?<![\w-]){re.escape(ident.casefold())}(?![\w-])", self.text) is not None

    def has_clock(self, hhmmss: str) -> bool:
        return any(c.startswith(hhmmss) for c in self.clocks) or hhmmss in self.text

    def has_number(self, token: str, unit: str) -> bool:
        x = float(token.replace(",", ""))
        frac = token.split("e")[0].partition(".")[2]
        tol = 0.5 * 10 ** -len(frac) + 1e-9
        scales = [1.0]
        if unit.startswith("km"):
            scales.append(1e-3)
        elif unit.startswith(("%", "percent")):
            scales.append(100.0)
        return any(abs(abs(n) * s - abs(x)) <= tol for n in self.nums for s in scales)


def atoms(text: str) -> dict[str, list[Any]]:
    """The checkable parts of a sentence."""
    t = _SOURCE_ID.sub(" ", text)
    ids = [m.group(0) for m in _NODE.finditer(t)]
    t = _NODE.sub(" ", t)
    ids += [m.group(0) for m in _ICAO.finditer(t)]
    t = _ICAO.sub(" ", t)
    clocks = [m.group(0) for m in _CLOCK.finditer(t)]
    t = _CLOCK.sub(" ", t)
    nums = [(m.group(0), t[m.end():m.end() + 9].strip().casefold()) for m in _NUM.finditer(t)]
    return {"ids": list(dict.fromkeys(ids)), "clocks": clocks, "numbers": nums}


def _supported(a: dict[str, list[Any]], idx: SourceIndex) -> set[str]:
    return {i for i in a["ids"] if idx.has_id(i)} | {c for c in a["clocks"] if idx.has_clock(c)} | \
        {n for n, unit in a["numbers"] if idx.has_number(n, unit)}


def check_claim(text: str, source_ids: list[str], index: dict[str, SourceIndex]) -> dict[str, Any]:
    a = atoms(text)
    every = set(a["ids"]) | set(a["clocks"]) | {n for n, _ in a["numbers"]}
    per_source = {s: _supported(a, index[s]) for s in dict.fromkeys(source_ids) if s in index}
    found: set[str] = set().union(*per_source.values()) if per_source else set()
    return {"checkable": bool(every), "missing_ids": [i for i in a["ids"] if i not in found],
            "missing_figures": sorted(every - found - set(a["ids"])),
            "citations": len(per_source), "supporting_citations": sum(bool(v) for v in per_source.values()),
            "elsewhere": {i: s for i in a["ids"] if i not in found for s, ix in index.items() if ix.has_id(i)}}


def build_index(sources: dict[str, Any]) -> dict[str, SourceIndex]:
    return {k: SourceIndex(s) for k, s in sources.items()}


def id_errors(args: dict[str, Any], sources: dict[str, Any]) -> list[str]:
    """Hard errors: an aircraft, event or node id the cited sources do not contain. Ids are never
    derived or rounded, so unlike a missing figure this is always a wrong citation or an invention."""
    index = build_index(sources)
    errs = []
    for kind, key in (("claims", "text"), ("hypotheses", "reasoning"), ("timeline", "text")):
        for i, item in enumerate(args.get(kind) or []):
            r = check_claim(str(item.get(key, "")), item.get("source_ids") or [], index)
            for m in r["missing_ids"]:
                hint = f"; it is in {r['elsewhere'][m]}" if m in r["elsewhere"] else "; no source contains it"
                errs.append(f"{kind}[{i}] mentions {m}, which its cited sources do not contain{hint}")
    return errs[:10]


def score(claims: list[dict[str, Any]], sources: dict[str, Any]) -> dict[str, Any]:
    """Citation metrics for one report.

    * grounded: share of checkable claims whose every id, figure and time is in the cited sources
    * citation precision: share of citations (on checkable claims) that support at least one of them
    """
    index = build_index(sources)
    rows = [check_claim(str(c.get("text", "")), c.get("source_ids") or [], index) for c in claims]
    chk = [r for r in rows if r["checkable"]]
    return {"claims": len(rows), "checkable": len(chk),
            "grounded": sum(not r["missing_ids"] and not r["missing_figures"] for r in chk),
            "citations": sum(r["citations"] for r in chk), "supporting_citations": sum(r["supporting_citations"] for r in chk),
            "ungrounded": [{"claim": str(c.get("text", ""))[:160], "missing": r["missing_ids"] + r["missing_figures"]}
                           for c, r in zip(claims, rows) if r["missing_ids"] or r["missing_figures"]]}

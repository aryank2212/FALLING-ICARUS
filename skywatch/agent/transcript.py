"""Record an investigation and replay it offline.

A transcript is one JSON file with everything that is not deterministic about an investigation: what
the brain said each turn and what every tool returned. Replaying it runs the *current* loop, checks
and report builder against those recorded turns, with no model, no network and no scenario. Uses:

* regression tests: a recorded case must keep producing the report stored in ``expected``
* debugging: step through what a remote model did, for free, as often as needed

    skywatch investigate --record case.json ...
    skywatch replay-case case.json --check

Provider-specific raw responses are not stored (they can carry opaque signatures and are not needed
to replay). Transcripts contain the incident's evidence, including sensor positions, so treat a
recording of a real case like the report itself.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from .brain import Brain, BrainTurn, ToolCall
from .tools import Registry, Tool, ToolContext, ToolResult
from .tools.base import call_key

FORMAT = 1


class ReplayError(RuntimeError):
    """The code asked for something the recording does not contain."""


class RecordingBrain(Brain):
    def __init__(self, inner: Brain, doc: dict[str, Any]):
        self.inner, self.doc = inner, doc
        self.name = inner.name

    def next(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BrainTurn:
        try:
            turn = self.inner.next(system, history, tools)
        except Exception as e:
            self.doc["turns"].append({"error": f"{type(e).__name__}: {str(e)[:200]}"})
            raise
        finally:
            self.name = self.doc["brain"] = self.inner.name   # brains learn their model name when they answer
        self.doc["turns"].append({"text": turn.text, "calls": [{"id": c.id, "name": c.name, "args": c.args} for c in turn.tool_calls]})
        return turn


class ReplayBrain(Brain):
    def __init__(self, doc: dict[str, Any]):
        self.turns = list(doc["turns"])
        self.name = doc["brain"]

    def next(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BrainTurn:
        if not self.turns:
            raise ReplayError("the recording has no more turns: the loop now asks for more than it did when this was recorded")
        t = self.turns.pop(0)
        if "error" in t:
            raise RuntimeError(t["error"])
        return BrainTurn(t["text"], [ToolCall(c["id"], c["name"], json.loads(json.dumps(c["args"]))) for c in t["calls"]])


def recording_registry(reg: Registry, doc: dict[str, Any]) -> Registry:
    out = Registry()

    def wrap(t: Tool) -> Tool:
        def fn(ctx: ToolContext, **kw: Any) -> ToolResult:
            key = call_key(t, kw)
            try:
                r = t.fn(ctx, **kw)
            except Exception as e:
                doc["tools"][key] = {"error": [type(e).__name__, str(e)[:300]]}
                raise
            doc["tools"][key] = {"data": r.data, "grade": r.grade, "origin": r.origin, "images": r.images}
            return r
        return replace(t, fn=fn)
    for t in reg.tools.values():
        out.add(wrap(t))
    return out


def replay_registry(reg: Registry, doc: dict[str, Any]) -> Registry:
    out = Registry()

    def wrap(t: Tool) -> Tool:
        def fn(ctx: ToolContext, **kw: Any) -> ToolResult:
            rec = doc["tools"].get(call_key(t, kw))
            if rec is None:
                raise ReplayError(f"no recorded result for {t.name}({json.dumps(kw, sort_keys=True)})")
            if "error" in rec:
                name, msg = rec["error"]
                raise type(name, (Exception,), {})(msg)   # same class name, so the brain-visible error is unchanged
            return ToolResult(json.loads(json.dumps(rec["data"])), rec["grade"], rec["origin"], list(rec.get("images", [])))
        return replace(t, fn=fn)
    for t in reg.tools.values():
        out.add(wrap(t))
    return out


def stable_view(report: dict[str, Any]) -> dict[str, Any]:
    """The parts of a report that must not change on replay (no timestamps, latencies or hashes)."""
    keys = ("incident_id", "brain", "summary", "classification", "confidence", "timeline", "claims", "hypotheses",
            "open_questions", "recommended_human_actions", "warnings", "rejected_uncited", "evidence_check")
    view = {k: report.get(k) for k in keys}
    view["sources"] = {k: {f: s[f] for f in ("tool", "args", "grade", "origin", "injection_suspected")}
                       for k, s in report["sources"].items()}
    return json.loads(json.dumps(view, default=str))


def new_doc(payload: dict[str, Any]) -> dict[str, Any]:
    return {"format": FORMAT, "brain": "", "payload": json.loads(json.dumps(payload, default=str)), "turns": [], "tools": {},
            "expected": None}


def save(doc: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str) + "\n")


def load(path: str | Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text())
    if doc.get("format") != FORMAT:
        raise ValueError(f"{path}: transcript format {doc.get('format')!r}, this version reads {FORMAT}")
    return doc


def diff(expected: Any, got: Any, where: str = "report") -> list[str]:
    if isinstance(expected, dict) and isinstance(got, dict):
        return [d for k in sorted(set(expected) | set(got)) for d in diff(expected.get(k), got.get(k), f"{where}.{k}")]
    if isinstance(expected, list) and isinstance(got, list) and len(expected) == len(got):
        return [d for i, (a, b) in enumerate(zip(expected, got)) for d in diff(a, b, f"{where}[{i}]")]
    return [] if expected == got else [f"{where}: recorded {str(expected)[:160]!r}, now {str(got)[:160]!r}"]

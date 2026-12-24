"""Analyst feedback -> threshold suggestions.

Each confirm / reject on an incident is logged with the fusion scores the
analyst saw. Once enough labels exist, we suggest the unknown_threshold that
best separates confirmed from rejected incidents. It is a suggestion shown to
the human, never applied automatically: an attacker who can submit feedback
should not be able to silently desensitise the system.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

MIN_LABELS = 10


class FeedbackLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, entry: dict[str, Any]) -> dict[str, Any]:
        entry = {**entry, "logged_at": time.time()}
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]


def last_verdicts(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The verdicts that stand: the newest one per incident, and none for an incident that was reopened.
    A corrected mis-click must not stay in the statistics."""
    out: dict[Any, dict[str, Any]] = {}
    for n, e in enumerate(entries):
        key = e.get("anchor") or n
        if e.get("verdict") in ("confirm", "reject"):
            out[key] = e
        elif e.get("verdict") == "reopen":
            out.pop(key, None)
    return list(out.values())


def suggest_unknown_threshold(entries: list[dict[str, Any]], current: float) -> dict[str, Any]:
    labelled = [(e["p_unknown"], e["verdict"] == "confirm") for e in last_verdicts(entries)
                if isinstance(e.get("p_unknown"), (int, float))]
    if len(labelled) < MIN_LABELS:
        return {"suggestion": None, "n_labels": len(labelled), "reason": f"need >= {MIN_LABELS} confirm/reject labels"}
    best_thr, best_acc = current, -1.0
    for k in range(20, 96, 2):
        thr = k / 100
        acc = sum((p >= thr) == y for p, y in labelled) / len(labelled)
        if acc > best_acc + 1e-9 or (abs(acc - best_acc) < 1e-9 and abs(thr - current) < abs(best_thr - current)):
            best_thr, best_acc = thr, acc
    cur_acc = sum((p >= current) == y for p, y in labelled) / len(labelled)
    return {"suggestion": best_thr, "current": current, "n_labels": len(labelled),
            "agreement_at_suggestion": round(best_acc, 3), "agreement_at_current": round(cur_acc, 3),
            "note": "Suggestion only. Apply it in Replay to see its effect before adopting it."}

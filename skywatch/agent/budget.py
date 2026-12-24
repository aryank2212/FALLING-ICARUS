"""Per-case investigation budgets and the parallel tool runner (roadmap item 25, limitation L9).

Before this module an investigation was bounded only by its number of brain turns, and the loop
ran tool calls strictly one after another. A budget now bounds the whole case:

* brain turns (`max_steps`, 20 by default, as before),
* tool executions (`max_tool_calls`),
* wall-clock time for the case (`timeout_s`) and for any single tool call (`tool_timeout_s`).

When any of these runs out, the brain is told so and gets one final turn in which only its report
is accepted. If it does not submit, the usual fail-closed minimal report is written.

Tool calls that the brain requests together in one turn run in parallel when the tool is marked
`parallel_safe` (it only reads, keeps no case state, and nothing else in the turn depends on it
running first). A tool that is not marked is a barrier: everything requested before it finishes
first and it runs alone, so a call such as `declare_scene` still takes effect before the calls that
follow it. Results are always logged, cited and hash-chained in the order the brain requested
them, never in completion order, so a report does not depend on which call happened to finish
first.

Python threads cannot be killed. A call that overruns its time limit is abandoned: its result is
discarded and the case moves on, while the thread finishes in the background, bounded by the
tool's own network timeout.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, fields
from typing import Any

# Settings a deployment can change without code (see .env.example). Turns stay a code-level
# choice per agent (MAX_STEPS), because each agent's plan is sized for its own limit.
ENV_VARS = {
    "max_tool_calls": "SKYWATCH_MAX_TOOL_CALLS",
    "timeout_s": "SKYWATCH_CASE_TIMEOUT_S",
    "tool_timeout_s": "SKYWATCH_TOOL_TIMEOUT_S",
    "workers": "SKYWATCH_TOOL_WORKERS",
}
MAX_WORKERS = 32

# Appended to the system prompt for the brain's final turn. Scripted brains look for it too.
BUDGET_EXHAUSTED = "BUDGET EXHAUSTED"


@dataclass(frozen=True)
class Budget:
    max_steps: int = 20            # brain turns
    max_tool_calls: int = 40       # tool executions for the whole case
    timeout_s: float = 600.0       # wall clock for the whole case; 0 = no limit
    tool_timeout_s: float = 60.0   # wall clock for one tool call; 0 = no limit
    workers: int = 8               # threads for calls requested together; 1 = one at a time

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be 0 or more")
        for name in ("timeout_s", "tool_timeout_s"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be a finite number of seconds, 0 or more (0 = no limit)")
        if not 1 <= self.workers <= MAX_WORKERS:
            raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, problems: list[str] | None = None,
                 **overrides: Any) -> Budget:
        """The defaults, overridden by SKYWATCH_* environment variables, then by keyword overrides.

        A malformed variable is ignored (its default stands) and described in `problems`, so a
        typo in .env shows up as a report warning instead of failing every investigation."""
        src = os.environ if env is None else env
        kinds = {f.name: f.type for f in fields(cls)}
        values: dict[str, Any] = {}
        for name, var in ENV_VARS.items():
            raw = (src.get(var) or "").strip()
            if not raw:
                continue
            try:
                one: dict[str, Any] = {name: int(raw) if kinds[name] == "int" else float(raw)}
                cls(**one)  # range check against the other defaults
            except ValueError as e:
                if problems is not None:
                    problems.append(f"ignored {var}={raw!r} ({e}); using the default {getattr(cls, name)}")
                continue
            values.update(one)
        values.update(overrides)
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def prompt(self) -> str:
        """Fixed text for the system prompt: the limits, and how to use parallel tool calls.
        It does not change during a case, so provider-side prompt caching keeps working."""
        limits = [f"{self.max_tool_calls} tool calls", f"{self.max_steps} turns"]
        if self.timeout_s:
            limits.append(f"about {self.timeout_s:.0f} seconds")
        text = "\n\nBudget for this case: at most " + ", ".join(limits) + "."
        if self.workers > 1:
            text += (" Request lookups that do not depend on each other together in one turn: read-only tools then run"
                     " in parallel, which is much faster than one call per turn.")
        return text


class Meter:
    """One case's consumption against its budget. Only the loop's own thread touches it."""

    def __init__(self, budget: Budget, t_start: float | None = None) -> None:
        self.budget = budget
        self.t_start = time.time() if t_start is None else t_start
        self.steps = 0            # brain turns taken
        self.tool_calls = 0       # tool executions started
        self.refused = 0          # calls not run because the budget was spent
        self.timed_out = 0        # calls abandoned at a time limit
        self.batches = 0          # turns in which two or more calls ran at once
        self.max_parallel = 0     # most calls running at once
        self.tool_s = 0.0         # sum of individual call durations
        self.tool_wall_s = 0.0    # wall time spent waiting for tools
        self.exhausted_by = ""    # steps | time | tool_calls, once the budget ran out
        self.stop = ""            # submitted | budget | no_submit | brain_error

    def elapsed(self) -> float:
        return time.time() - self.t_start

    def deadline(self) -> float | None:
        return self.t_start + self.budget.timeout_s if self.budget.timeout_s else None

    def time_left(self) -> float | None:
        d = self.deadline()
        return None if d is None else max(0.0, d - time.time())

    def calls_left(self) -> int:
        return max(0, self.budget.max_tool_calls - self.tool_calls)

    def exhausted(self) -> str:
        """Which limit has run out ('' if none)."""
        if self.steps >= self.budget.max_steps:
            return "steps"
        left = self.time_left()
        if left is not None and left <= 0:
            return "time"
        if self.calls_left() <= 0:
            return "tool_calls"
        return ""

    def low(self) -> bool:
        """True once a quarter or less of the tool calls or of the time is left."""
        b = self.budget
        if self.calls_left() <= max(1, b.max_tool_calls // 4):
            return True
        left = self.time_left()
        return left is not None and left <= b.timeout_s / 4

    def describe(self, reason: str) -> str:
        b = self.budget
        return {"steps": f"{b.max_steps} brain turns", "time": f"{b.timeout_s:g} s",
                "tool_calls": f"{b.max_tool_calls} tool calls"}.get(reason, reason)

    def prompt_note(self, submit_name: str) -> str:
        """Extra system-prompt text for this turn: nothing while the budget is comfortable."""
        if self.exhausted_by:
            return (f"\n\n{BUDGET_EXHAUSTED} ({self.describe(self.exhausted_by)} used): no more tools will run. "
                    f"Call {submit_name} now with the evidence you already have.")
        if self.low():
            left = self.time_left()
            secs = f" and about {left:.0f} seconds" if left is not None else ""
            return (f"\n\nBudget left: {self.calls_left()} tool calls{secs}. Prioritise the evidence that best "
                    f"separates your hypotheses, then call {submit_name}.")
        return ""

    def usage(self) -> dict[str, Any]:
        return {"limits": self.budget.to_dict(), "steps": self.steps, "tool_calls": self.tool_calls,
                "refused_calls": self.refused, "timed_out_calls": self.timed_out,
                "parallel_batches": self.batches, "max_parallel": self.max_parallel,
                "tool_s": round(self.tool_s, 3), "tool_wall_s": round(self.tool_wall_s, 3),
                "elapsed_s": round(self.elapsed(), 3), "exhausted_by": self.exhausted_by, "stop": self.stop}


def describe_usage(u: dict[str, Any]) -> str:
    """One line for the report: what the case used, against which limits, and how it ended."""
    lim = u.get("limits", {})
    s = f"{u.get('steps', 0)} brain turns, {u.get('tool_calls', 0)} tool calls"
    if u.get("parallel_batches"):
        s += f" ({u['parallel_batches']} parallel batches, up to {u.get('max_parallel', 0)} at once)"
    s += f", {float(u.get('elapsed_s', 0)):.1f} s"
    extra = []
    if u.get("refused_calls"):
        extra.append(f"{u['refused_calls']} calls refused")
    if u.get("timed_out_calls"):
        extra.append(f"{u['timed_out_calls']} calls timed out")
    if u.get("exhausted_by"):
        extra.append(f"ran out of {u['exhausted_by'].replace('_', ' ')}")
    if extra:
        s += "; " + ", ".join(extra)
    t = float(lim.get("timeout_s", 0) or 0)
    return (s + f". Limits: {lim.get('max_steps', '?')} turns, {lim.get('max_tool_calls', '?')} tool calls, "
            + (f"{t:g} s" if t else "no time limit") + f". Ended: {u.get('stop', '?')}.")


@dataclass
class Outcome:
    value: Any = None
    error: str | None = None
    seconds: float = 0.0
    timed_out: bool = False
    ran: bool = True          # False: never started (the case ran out of time first)


class ToolRunner:
    """Runs a case's tool calls on a small thread pool and returns results in request order."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self._pool: ThreadPoolExecutor | None = None

    def run(self, jobs: list[Callable[[], Any]], call_timeout_s: float = 0.0,
            deadline: float | None = None) -> list[Outcome]:
        """Run `jobs` concurrently (at most `workers` at a time). A job that raises becomes an
        error outcome. A job still running `call_timeout_s` after it started, or when the
        wall-clock `deadline` (time.time() value) passes, is abandoned; jobs that never started
        by the deadline are cancelled."""
        if not jobs:
            return []
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="skywatch-tool")
        mono_deadline = None if deadline is None else time.monotonic() + (deadline - time.time())
        started: dict[int, float] = {}

        def task(i: int, job: Callable[[], Any]) -> Outcome:
            t = started[i] = time.monotonic()
            try:
                return Outcome(job(), None, time.monotonic() - t)
            except Exception as e:  # a failing tool is evidence of a failure, not a crash of the case
                return Outcome(None, f"{type(e).__name__}: {str(e)[:300]}", time.monotonic() - t)

        futs: list[Future[Outcome]] = [self._pool.submit(task, i, job) for i, job in enumerate(jobs)]
        out: list[Outcome | None] = [None] * len(jobs)
        pending = set(range(len(jobs)))
        while pending:
            for i in [i for i in pending if futs[i].done()]:
                out[i] = futs[i].result()
                pending.discard(i)
            if not pending:
                break
            now = time.monotonic()
            if mono_deadline is not None and now >= mono_deadline:
                for i in pending:
                    if futs[i].cancel():
                        out[i] = Outcome(None, "not run: the case's time budget ran out first", 0.0, ran=False)
                    else:
                        ran_s = now - started.get(i, now)
                        out[i] = Outcome(None, f"TimeoutError: abandoned after {ran_s:.1f} s when the case's time "
                                               "budget ran out", ran_s, timed_out=True)
                break
            if call_timeout_s:
                for i in [i for i in pending if i in started and now - started[i] >= call_timeout_s]:
                    out[i] = Outcome(None, f"TimeoutError: the call exceeded its {call_timeout_s:g} s limit "
                                           "and was abandoned", now - started[i], timed_out=True)
                    pending.discard(i)
                if not pending:
                    break
            waits: list[float] = []
            if mono_deadline is not None:
                waits.append(mono_deadline - now)
            if call_timeout_s:
                waits += [started[i] + call_timeout_s - now for i in pending if i in started]
                if any(i not in started for i in pending):
                    waits.append(0.05)  # queued behind busy workers: look again soon for its start time
            wait([futs[i] for i in pending], timeout=max(0.0, min(waits)) if waits else None,
                 return_when=FIRST_COMPLETED)
        return [o if o is not None else Outcome(None, "internal error: no result") for o in out]

    def close(self) -> None:
        """Release the pool without waiting for abandoned calls."""
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

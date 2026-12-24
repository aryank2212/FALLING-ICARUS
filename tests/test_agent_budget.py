"""Per-case budgets and parallel tool calls (agent/budget.py, roadmap item 25)."""

import threading
import time

import httpx
import pytest

from skywatch.agent.brain import Brain, BrainTurn, ScriptedBrain, ToolCall
from skywatch.agent.budget import BUDGET_EXHAUSTED, Budget, ToolRunner, describe_usage
from skywatch.agent.investigator import investigate_incident, run_loop
from skywatch.agent.memory import ClaimGraph
from skywatch.agent.tools.base import HOST_CONCURRENCY, Registry, Tool, ToolContext, ToolResult, obj
from skywatch.pipeline import run_fusion

SUBMIT = {"name": "submit_report", "description": "Submit.",
          "parameters": obj({"summary": {"type": "string"}}, ["summary"])}
FALLBACK = {"summary": "fallback", "classification": "unresolved", "confidence": 0.0, "claims": [], "hypotheses": []}


def registry(*tools):
    reg = Registry()
    for t in tools:
        reg.add(t)
    return reg


def num_tool(name, fn, parallel_safe=True):
    return Tool(name, name, obj({"n": {"type": "integer"}}, ["n"]), fn, "A", parallel_safe=parallel_safe)


class Plan(Brain):
    """Plays fixed turns (lists of (tool, args)); then submits. Records the system prompt of every turn."""
    name = "plan"

    def __init__(self, turns, submit_when_told=True):
        self.turns, self.submit_when_told, self.systems = list(turns), submit_when_told, []

    def next(self, system, history, tools):
        self.systems.append(system)
        k = len(self.systems)
        if self.turns and not (self.submit_when_told and BUDGET_EXHAUSTED in system):
            return BrainTurn(None, [ToolCall(f"c{k}-{i}", n, a) for i, (n, a) in enumerate(self.turns.pop(0))])
        return BrainTurn("done", [ToolCall("r", "submit_report", {"summary": "ok"})])


def run(reg, brain, budget, world=None):
    ctx = ToolContext(world=world if world is not None else {}, fusion=None)
    history = [{"role": "user", "text": "Investigate."}]
    t = time.perf_counter()
    rep = run_loop("CASE-1", "system", history, reg, ctx, ClaimGraph(), brain, SUBMIT,
                   lambda a, g, used, c: [], FALLBACK, budget=budget)
    return rep, history, time.perf_counter() - t


def test_budget_defaults_env_and_bad_values():
    assert Budget.from_env({}) == Budget()
    b = Budget.from_env({"SKYWATCH_MAX_TOOL_CALLS": "5", "SKYWATCH_CASE_TIMEOUT_S": "30", "SKYWATCH_TOOL_TIMEOUT_S": "0",
                         "SKYWATCH_TOOL_WORKERS": "1"}, max_steps=7)
    assert (b.max_steps, b.max_tool_calls, b.timeout_s, b.tool_timeout_s, b.workers) == (7, 5, 30.0, 0.0, 1)
    problems: list[str] = []
    b = Budget.from_env({"SKYWATCH_MAX_TOOL_CALLS": "lots", "SKYWATCH_TOOL_WORKERS": "0", "SKYWATCH_CASE_TIMEOUT_S": "nan",
                         "SKYWATCH_TOOL_TIMEOUT_S": "-1"}, problems=problems)
    assert b == Budget() and len(problems) == 4
    assert all(v in " ".join(problems) for v in ("SKYWATCH_MAX_TOOL_CALLS", "SKYWATCH_TOOL_WORKERS", "SKYWATCH_CASE_TIMEOUT_S"))
    with pytest.raises(ValueError):
        Budget(workers=0)
    with pytest.raises(ValueError):
        Budget(max_steps=0)


def test_calls_requested_together_run_in_parallel_but_log_in_request_order():
    def slow(ctx, n):
        time.sleep(0.4 - 0.1 * n)  # the first call requested finishes last
        return ToolResult({"n": n}, "A", "test")

    reg = registry(num_tool("slow", slow))
    turn = [("slow", {"n": n}) for n in range(4)]
    par, hist, t_par = run(reg, Plan([turn]), Budget(workers=4))
    seq, _, t_seq = run(reg, Plan([turn]), Budget(workers=1))
    assert t_seq >= 0.95 and t_par < 0.65 * t_seq, (t_par, t_seq)
    # sources, their ids and the messages the brain sees follow the request order, not completion order
    assert [s["data"]["n"] for s in par.sources.values()] == [0, 1, 2, 3] == [s["data"]["n"] for s in seq.sources.values()]
    assert [m["call_id"] for m in hist if m["role"] == "tool"] == ["c1-0", "c1-1", "c1-2", "c1-3"]
    assert [m["content"]["source_id"] for m in hist if m["role"] == "tool"] == ["S1", "S2", "S3", "S4"]
    u = par.budget
    assert u["stop"] == "submitted" and u["tool_calls"] == 4 and u["parallel_batches"] == 1 and u["max_parallel"] == 4
    assert seq.budget["parallel_batches"] == 0 and seq.budget["max_parallel"] == 1
    assert par.steps[0]["tools_s"] < 0.65 * seq.steps[0]["tools_s"]


def test_a_tool_that_is_not_parallel_safe_is_a_barrier():
    spans: dict[str, tuple[float, float]] = {}

    def read(ctx, n):
        t = time.monotonic()
        time.sleep(0.15)
        spans[f"read{n}"] = (t, time.monotonic())
        return ToolResult({"n": n, "gate_seen": ctx.world.get("gate", False)}, "A", "test")

    def gate(ctx, n):
        t = time.monotonic()
        time.sleep(0.1)
        ctx.world["gate"] = True
        spans["gate"] = (t, time.monotonic())
        return ToolResult({"gate": True}, "E", "test")

    reg = registry(num_tool("read", read), num_tool("gate", gate, parallel_safe=False))
    turn = [("read", {"n": 0}), ("read", {"n": 1}), ("gate", {"n": 0}), ("read", {"n": 2}), ("read", {"n": 3})]
    rep, _, _ = run(reg, Plan([turn]), Budget(workers=8))
    seen = {s["data"]["n"]: s["data"]["gate_seen"] for s in rep.sources.values() if s["tool"] == "read"}
    assert seen == {0: False, 1: False, 2: True, 3: True}
    g0, g1 = spans["gate"]
    assert all(e <= g0 or s >= g1 for k, (s, e) in spans.items() if k != "gate")  # nothing overlaps the barrier
    assert rep.budget["parallel_batches"] == 2


def test_tool_call_budget_refuses_extra_calls_then_asks_for_the_report():
    ran = []

    def echo(ctx, n):
        ran.append(n)
        return ToolResult({"n": n}, "A", "test")

    brain = Plan([[("echo", {"n": n}) for n in range(4)], [("echo", {"n": 9})]])
    rep, hist, _ = run(registry(num_tool("echo", echo)), brain, Budget(max_tool_calls=2))
    assert sorted(ran) == [0, 1]
    refused = [m["content"]["error"] for m in hist if m["role"] == "tool" and "error" in m["content"]]
    assert len(refused) == 2 and all("tool-call budget" in e for e in refused)
    assert BUDGET_EXHAUSTED not in brain.systems[0] and BUDGET_EXHAUSTED in brain.systems[1]
    u = rep.budget
    assert (u["stop"], u["exhausted_by"], u["tool_calls"], u["refused_calls"]) == ("submitted", "tool_calls", 2, 2)
    assert rep.summary.endswith("ok") and any(w.startswith("budget exhausted") for w in rep.warnings)


def test_brain_that_never_submits_gets_one_final_turn_then_a_fail_closed_report():
    ran = []

    def echo(ctx, n):
        ran.append(n)
        return ToolResult({"n": n}, "A", "test")

    brain = Plan([[("echo", {"n": n})] for n in range(10)], submit_when_told=False)
    rep, _, _ = run(registry(num_tool("echo", echo)), brain, Budget(max_steps=2))
    assert ran == [0, 1] and len(brain.systems) == 3 and BUDGET_EXHAUSTED in brain.systems[-1]
    assert rep.classification == "unresolved" and rep.summary == "fallback"
    assert (rep.budget["stop"], rep.budget["exhausted_by"], rep.budget["refused_calls"]) == ("budget", "steps", 1)


def test_case_deadline_abandons_a_hung_call():
    release = threading.Event()

    def hang(ctx, n):
        release.wait(10)
        return ToolResult({"n": n}, "A", "test")

    try:
        rep, hist, wall = run(registry(num_tool("hang", hang)), Plan([[("hang", {"n": 0})]]), Budget(timeout_s=0.5, tool_timeout_s=0))
    finally:
        release.set()
    assert wall < 3
    err = next(m["content"]["error"] for m in hist if m["role"] == "tool")
    assert "abandoned" in err and "time budget" in err
    assert (rep.budget["timed_out_calls"], rep.budget["exhausted_by"], rep.budget["stop"]) == (1, "time", "submitted")


def test_per_call_timeout_keeps_the_rest_of_the_turn():
    release = threading.Event()

    def hang(ctx, n):
        release.wait(10)
        return ToolResult({"n": n}, "A", "test")

    def fast(ctx, n):
        return ToolResult({"n": n}, "A", "test")

    reg = registry(num_tool("hang", hang), num_tool("fast", fast))
    try:
        rep, hist, wall = run(reg, Plan([[("hang", {"n": 0}), ("fast", {"n": 1})]]), Budget(tool_timeout_s=0.3))
    finally:
        release.set()
    assert wall < 2
    contents = [m["content"] for m in hist if m["role"] == "tool"]
    assert "exceeded its 0.3 s limit" in contents[0]["error"] and contents[1]["data"] == {"n": 1}
    assert rep.budget["timed_out_calls"] == 1 and rep.budget["stop"] == "submitted" and not rep.budget["exhausted_by"]


def test_a_failing_call_in_a_parallel_batch_is_an_error_result():
    def flaky(ctx, n):
        if n == 1:
            raise ValueError("boom")
        return ToolResult({"n": n}, "A", "test")

    rep, hist, _ = run(registry(num_tool("flaky", flaky)), Plan([[("flaky", {"n": 0}), ("flaky", {"n": 1})]]), Budget())
    contents = [m["content"] for m in hist if m["role"] == "tool"]
    assert contents[0]["data"] == {"n": 0} and contents[1] == {"error": "ValueError: boom"}
    assert len(rep.sources) == 1


def test_runner_returns_results_in_order_and_cancels_queued_jobs_at_the_deadline():
    runner = ToolRunner(1)
    try:
        outs = runner.run([lambda: time.sleep(0.3), lambda: "never"], deadline=time.time() + 0.1)
    finally:
        runner.close()
    assert outs[0].timed_out and not outs[1].ran and "not run" in (outs[1].error or "")


def _incident(scenario):
    out = run_fusion(scenario.stations, scenario.tracks, scenario.events)
    return out, out.incidents[0]


def _content(rep):
    return ([(s["tool"], s["args"], s["data"]) for s in rep.sources.values()], rep.claims, rep.hypotheses,
            rep.classification, rep.confidence, rep.timeline, rep.warnings)


class OneAtATime(ScriptedBrain):
    """The scripted brain as it was before fan-out: one tool call per turn."""

    def next(self, system, history, tools):
        t = super().next(system, history, tools)
        return BrainTurn(t.text, t.tool_calls[:1], t.raw)


def test_scripted_investigation_fans_out_with_the_same_report(scenario):
    out, inc = _incident(scenario)
    par = investigate_incident(inc, out, scenario, brain=ScriptedBrain(), offline=True, budget=Budget(workers=8))
    seq = investigate_incident(inc, out, scenario, brain=ScriptedBrain(), offline=True, budget=Budget(workers=1))
    old = investigate_incident(inc, out, scenario, brain=OneAtATime(), offline=True, budget=Budget(workers=1))
    assert _content(par) == _content(seq) == _content(old) and not par.warnings
    # one turn for the independent lookups, one for the GNSS check, one to submit (it was one turn per tool)
    assert len(par.steps) <= 3 < par.budget["tool_calls"] == old.budget["tool_calls"] < len(old.steps)
    assert par.budget["parallel_batches"] >= 1 and seq.budget["parallel_batches"] == 0


def test_scripted_brain_reports_what_it_has_when_the_budget_runs_out(scenario):
    out, inc = _incident(scenario)
    rep = investigate_incident(inc, out, scenario, brain=ScriptedBrain(), offline=True, budget=Budget(max_tool_calls=3))
    assert rep.budget["stop"] == "submitted" and rep.budget["exhausted_by"] == "tool_calls"
    assert len(rep.sources) == 1 + 3 and rep.claims  # partial evidence, still cited
    for item in rep.claims + rep.hypotheses:
        assert all(s in rep.sources for s in item["source_ids"])


def test_bad_env_values_surface_as_report_warnings(scenario, monkeypatch):
    monkeypatch.setenv("SKYWATCH_MAX_TOOL_CALLS", "many")
    out, inc = _incident(scenario)
    rep = investigate_incident(inc, out, scenario, brain=ScriptedBrain(), offline=True)
    assert any("ignored SKYWATCH_MAX_TOOL_CALLS='many'" in w for w in rep.warnings)
    assert rep.budget["limits"]["max_tool_calls"] == Budget().max_tool_calls


def test_report_carries_and_signs_its_budget(scenario):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from skywatch.agent.integrity import sign_report, verify_report
    out, inc = _incident(scenario)
    rep = investigate_incident(inc, out, scenario, brain=ScriptedBrain(), offline=True)
    d = rep.to_dict()
    assert d["budget"]["limits"] == Budget().to_dict() and d["budget"]["stop"] == "submitted"
    assert "**Budget:** " + describe_usage(d["budget"]) in rep.markdown()
    assert verify_report(sign_report(d, Ed25519PrivateKey.generate()))["signature_valid"]


def test_dashboard_investigation_runs_under_the_default_budget(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from skywatch.dashboard.app import create_app
    from skywatch.sim.synthetic import generate
    monkeypatch.setenv("SKYWATCH_OFFLINE", "1")
    client = TestClient(create_app(generate(seed=102), data_dir=tmp_path, brain_kind="scripted"))
    inc = client.get("/api/state").json()["incidents"][0]["incident_id"]
    rep = client.post(f"/api/investigate/{inc}").json()
    assert rep["budget"]["limits"] == Budget().to_dict() and rep["budget"]["stop"] == "submitted"
    assert len(rep["steps"]) <= 3


def test_requests_per_public_host_are_capped():
    lock, active, peak = threading.Lock(), [0], [0]

    def handler(req):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.15)
        with lock:
            active[0] -= 1
        return httpx.Response(200, json={"ok": True})

    ctx = ToolContext(world=None, fusion=None, offline=False, http=httpx.Client(transport=httpx.MockTransport(handler)))
    threads = [threading.Thread(target=ctx.get_json, args=("https://overpass-api.de/api/interpreter",), kwargs={"data": "q"})
               for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == HOST_CONCURRENCY


def test_safe_fetcher_never_keeps_cookies_even_when_shared_between_threads():
    from skywatch.osint.fetch import SafeFetcher

    def handler(req):
        return httpx.Response(200, headers={"set-cookie": "s=1; Path=/"}, content=req.headers.get("cookie", "none").encode())

    f = SafeFetcher(lambda h: ["93.184.215.14"], httpx.MockTransport(handler))
    results: list[str] = []
    threads = [threading.Thread(target=lambda: results.append(f.get("http://good.example/").text())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ["none"] * 8 and len(f.client.cookies.jar) == 0


def test_which_case_tools_may_run_in_parallel():
    from skywatch.agent.photo import photo_tools
    from skywatch.agent.tools import default_registry
    from skywatch.agent.verify_case import verify_tools
    assert all(t.parallel_safe for t in default_registry().tools.values())  # incident tools only read
    photo = {n for n, t in photo_tools().tools.items() if t.parallel_safe}
    assert photo == {"image_metadata", "osm_name_search", "sun_position", "weather"}  # scene gate, files, Nominatim pace stay serial
    verify = {n for n, t in verify_tools().tools.items() if t.parallel_safe}
    assert verify == {"domain_lookup", "archive_lookup"}  # the scope-widening tools run alone


def test_workbench_agent_leaves_room_for_slow_local_models(tmp_path, monkeypatch):
    from skywatch.agent import case_agent
    seen = []

    def fake_loop(*a, budget=None, **k):
        seen.append(budget)
    monkeypatch.setattr(case_agent, "run_loop", fake_loop)
    case = {"case_id": "C1", "sources": {}}
    case_agent.investigate_case(case, tmp_path, brain=ScriptedBrain(), online=False)
    monkeypatch.setenv("SKYWATCH_TOOL_TIMEOUT_S", "30")
    case_agent.investigate_case(case, tmp_path, brain=ScriptedBrain(), online=False)
    assert seen[0].tool_timeout_s > 180 and seen[0].max_steps == case_agent.MAX_STEPS
    assert seen[1].tool_timeout_s == 30          # an explicit setting always wins

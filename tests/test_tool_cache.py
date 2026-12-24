from skywatch.agent.tools import Tool, ToolContext, ToolResult, cached, default_registry


def test_cache_hits_within_a_case_only():
    calls = []

    def fn(ctx, **kw):
        calls.append(kw)
        return ToolResult({"n": len(calls)}, "C", "test")
    t = cached(Tool("probe", "d", {"type": "object", "properties": {}}, fn))
    a, b = ToolContext(world=None, fusion=None), ToolContext(world=None, fusion=None)
    r1 = t.fn(a, x=1, y=2)
    r2 = t.fn(a, y=2, x=1)            # same call, different keyword order
    r3 = t.fn(a, x=2, y=2)
    r4 = t.fn(b, x=1, y=2)            # another case: no sharing
    assert r1 is r2 and r3.data == {"n": 2} and r4.data == {"n": 3} and len(calls) == 3
    assert a.__dict__["_tool_cache_hits"] == 1 and "_tool_cache_hits" not in b.__dict__


def test_errors_are_not_cached():
    n = []

    def flaky(ctx, **kw):
        n.append(1)
        if len(n) == 1:
            raise TimeoutError("slow API")
        return ToolResult({}, "C", "t")
    t = cached(Tool("flaky", "d", {"type": "object", "properties": {}}, flaky))
    ctx = ToolContext(world=None, fusion=None)
    try:
        t.fn(ctx)
    except TimeoutError:
        pass
    assert t.fn(ctx).data == {} and len(n) == 2


def test_registry_tools_are_cached_and_investigation_still_works():
    from skywatch.agent.brain import ScriptedBrain
    from skywatch.agent.investigator import investigate_incident
    from skywatch.pipeline import run_fusion
    from skywatch.sim.synthetic import generate
    assert default_registry().tools
    sc = generate(seed=7, duration_s=1200)
    out = run_fusion(sc.stations, sc.tracks, sc.events)
    rep = investigate_incident(out.incidents[0], out, sc, brain=ScriptedBrain(), offline=True)
    assert rep.claims and rep.sources


def test_equal_calls_in_one_parallel_turn_make_one_request():
    import time
    from concurrent.futures import ThreadPoolExecutor
    calls = []

    def fn(ctx, x):
        calls.append(x)
        time.sleep(0.1)
        return ToolResult({"x": x}, "C", "test")
    t = cached(Tool("probe", "d", {"type": "object", "properties": {}}, fn, parallel_safe=True))
    assert t.parallel_safe                 # the cache wrapper must not turn a parallel tool into a serial one
    ctx = ToolContext(world=None, fusion=None)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda x: t.fn(ctx, x=x), [1, 1, 1, 2, 2, 1]))
    assert sorted(calls) == [1, 2] and [r.data["x"] for r in got] == [1, 1, 1, 2, 2, 1]
    assert ctx.__dict__["_tool_cache_hits"] == 4

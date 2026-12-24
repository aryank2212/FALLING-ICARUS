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


def test_equivalent_calls_share_one_entry():
    calls = []

    def fn(ctx, lat, radius_km=20.0):
        calls.append(lat)
        return ToolResult({"n": len(calls)}, "C", "test")
    t = cached(Tool("probe", "d", {"type": "object", "properties": {}}, fn))
    ctx = ToolContext(world=None, fusion=None)
    assert t.fn(ctx, lat=52) is t.fn(ctx, lat=52.0, radius_km=20) and len(calls) == 1


def test_rerun_of_a_case_reuses_web_results_and_says_so():
    from skywatch.agent.tools import RerunCache
    n = []

    def fn(ctx, x):
        n.append(x)
        return ToolResult({"n": len(n)}, "B", "https://api.example/x")
    import skywatch.agent.tools as tools
    tools.RERUNS.clear()
    t = cached(Tool("web", "d", {"type": "object", "properties": {}}, fn), across_reruns=True)

    def ctx(case, offline=False):
        return ToolContext(world=None, fusion=None, offline=offline, case_id=case)
    first, second = t.fn(ctx("a"), x=1), t.fn(ctx("a"), x=1)
    assert len(n) == 1 and second.data == first.data and "cached, fetched" in second.origin and "cached" not in first.origin
    t.fn(ctx("b"), x=1)                    # another case never sees it
    t.fn(ctx("a", offline=True), x=1)      # nor does offline scenario data mix with it
    assert len(n) == 3
    tools.RERUNS.clear()
    c = RerunCache(ttl_s=-1)
    c.put("a", "k", first)
    assert c.get("a", "k") is None         # expired


def test_registry_outage_is_an_error_not_an_unknown_airframe():
    import httpx
    import pytest

    from skywatch.agent.tools.web import aircraft_registry
    status = [503]
    ctx = ToolContext(world=None, fusion=None, offline=False,
                      http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status[0]))))
    with pytest.raises(httpx.HTTPStatusError):
        aircraft_registry(ctx, "4ab12f")
    status[0] = 404
    assert aircraft_registry(ctx, "4ab12f").data == {"found": False}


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

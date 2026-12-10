"""POST /api/verify/investigate: the agent verifies a public URL; the report is signed and stored."""

from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException, Request

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    from starlette.concurrency import run_in_threadpool

    @app.post("/api/verify/investigate")
    async def verify_investigate(req: Request) -> dict[str, Any]:
        from ...agent.brain import make_brain
        from ...agent.integrity import sign_report, verify_report
        from ...agent.verify_case import investigate_url
        raw = await req.body()
        if len(raw) > 20_000:
            raise HTTPException(413, "request too large")
        try:
            b = json.loads(raw)
        except json.JSONDecodeError:
            raise HTTPException(400, "invalid JSON") from None
        if not isinstance(b, dict):
            raise HTTPException(400, "expected a JSON object")
        url = b.get("url")
        if not isinstance(url, str) or not url.strip().lower().startswith(("http://", "https://")) or len(url) > 2000:
            raise HTTPException(400, "'url' must be an http(s) URL of at most 2000 characters")
        claim, claimed_time = b.get("claim"), b.get("claimed_time")
        for name, v, n in (("claim", claim, 2000), ("claimed_time", claimed_time, 40)):
            if v is not None and (not isinstance(v, str) or len(v) > n):
                raise HTTPException(400, f"'{name}' must be a string of at most {n} characters")
        try:
            brain = make_brain(ctx.brain_kind)
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e
        out = ctx.data_dir / "verify"
        rep = await run_in_threadpool(investigate_url, url.strip(), claim or None, claimed_time or None, brain, None, out)
        d = sign_report(rep.to_dict(), ctx.state.signing_key)
        store = out / "reports"
        store.mkdir(parents=True, exist_ok=True)
        (store / f"{rep.incident_id}.json").write_text(json.dumps(d, default=str))
        rep.signed_at, rep.signature = d["signed_at"], d["signature"]
        (store / f"{rep.incident_id}.md").write_text(rep.markdown())
        d["_integrity"] = verify_report(d, [ctx.state.public_key_b64])
        return d

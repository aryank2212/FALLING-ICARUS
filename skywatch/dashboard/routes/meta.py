"""Small meta endpoints: version and the list of UI extensions to load."""

from __future__ import annotations

from typing import Any

from . import RouteContext

READ_ONLY_EXTENSIONS = {"11-tdoa.js", "14-export.js", "20-nodes.js", "28-report-html.js", "47-deeplink.js", "50-gnss-trend.js",
                        "90-demo.js"}


def register(app: Any, ctx: RouteContext) -> None:
    from ... import __version__
    from ..app import STATIC

    @app.get("/api/version")
    def version() -> dict[str, str]:
        return {"version": __version__}

    @app.get("/api/ui/extensions")
    def ui_extensions() -> list[str]:
        """Scripts in static/ext/ are loaded by the dashboard in name order (see SKY API in index.html)."""
        names = sorted(p.name for p in (STATIC / "ext").glob("*.js"))
        if ctx.state.read_only:   # the rest need endpoints that the demo refuses
            names = [n for n in names if n in READ_ONLY_EXTENSIONS]
        return [f"/static/ext/{n}" for n in names]

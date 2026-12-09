"""Small meta endpoints: version and the list of UI extensions to load."""

from __future__ import annotations

from typing import Any

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    from ... import __version__
    from ..app import STATIC

    @app.get("/api/version")
    def version() -> dict[str, str]:
        return {"version": __version__}

    @app.get("/api/ui/extensions")
    def ui_extensions() -> list[str]:
        """Scripts in static/ext/ are loaded by the dashboard in name order (see SKY API in index.html)."""
        return [f"/static/ext/{p.name}" for p in sorted((STATIC / "ext").glob("*.js"))]

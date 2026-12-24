"""The dashboard page, the phone node page and the server clock."""

from __future__ import annotations

import time
from typing import Any

from fastapi.responses import FileResponse

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    from ..app import STATIC

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/node")
    def node_page() -> FileResponse:
        return FileResponse(STATIC / "node.html")

    @app.get("/api/time")
    def server_time() -> dict[str, float]:
        return {"t": time.time()}

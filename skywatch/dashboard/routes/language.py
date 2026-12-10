"""`POST /api/desk/language`: offline script and language hints for the verification desk."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from . import RouteContext


class LangReq(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


def register(app: Any, ctx: RouteContext) -> None:
    from ...osint.language import detect

    @app.post("/api/desk/language")
    def language(req: LangReq) -> dict[str, Any]:
        return detect(req.text)

"""Dashboard route plugins.

Each module in this package defines ``register(app, ctx)`` and adds its routes to the
FastAPI ``app``. ``ctx`` is a :class:`RouteContext` with the shared state and helpers.
New API features add a module here instead of editing ``app.py``. Modules starting
with ``_`` are skipped.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RouteContext:
    state: Any                       # dashboard.state.State (world, fusion output, lock, data_dir, signing key)
    brain_kind: str | None           # passed to agent.brain.make_brain
    data_dir: Path
    incident: Callable[[str], Any]   # incident_id -> Incident, raises HTTP 404
    is_image: Callable[[bytes], bool]


def register_all(app: Any, ctx: RouteContext) -> list[str]:
    loaded = []
    for m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if m.name.startswith("_"):
            continue
        importlib.import_module(f"{__name__}.{m.name}").register(app, ctx)
        loaded.append(m.name)
    return loaded

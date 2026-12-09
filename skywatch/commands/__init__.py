"""CLI command plugins.

Each module in this package defines ``register(sub)``, where ``sub`` is the argparse
subparsers object, and adds its own subcommands with ``set_defaults(fn=...)``.
New features add a module here instead of editing ``cli.py``, so parallel work does
not collide. Modules starting with ``_`` are skipped. A duplicate command name fails
loudly (argparse raises), which a test checks.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any


def register_all(sub: Any) -> list[str]:
    loaded = []
    for m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if m.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{__name__}.{m.name}")
        mod.register(sub)
        loaded.append(m.name)
    return loaded

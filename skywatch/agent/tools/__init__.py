from .base import Registry, Tool, ToolContext, ToolResult, validate_args
from . import local, web


def default_registry() -> Registry:
    reg = Registry()
    for t in local.tools() + web.tools():
        reg.add(t)
    return reg


__all__ = ["Registry", "Tool", "ToolContext", "ToolResult", "validate_args", "default_registry"]

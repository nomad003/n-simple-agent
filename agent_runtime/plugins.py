"""Explicit, instance-local contributions. No discovery or global registry."""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .events import Event, Observer
from .tools import Tool, ToolPolicy
from .tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Plugin:
    """Trusted contributions. Policy decisions are separate from observers."""

    name: str
    tools: tuple[Tool[Any], ...] = ()
    on_event: Observer | None = None
    tool_policy: ToolPolicy | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("plugin name is required")
        object.__setattr__(self, "tools", tuple(self.tools))
        if self.tool_policy is not None and not callable(self.tool_policy):
            raise TypeError("tool_policy must be callable")
        handler = self.on_event
        if handler is not None and (
            not callable(handler)
            or inspect.iscoroutinefunction(handler)
            or inspect.iscoroutinefunction(type(handler).__call__)
        ):
            raise TypeError("on_event must be a synchronous callback")


class PluginSet:
    """Validate the complete inventory before the first event or model call."""

    def __init__(self, plugins: Iterable[Plugin]) -> None:
        self._plugins = tuple(plugins)
        names: set[str] = set()
        for plugin in self._plugins:
            if plugin.name in names:
                raise ValueError(f"duplicate plugin: {plugin.name}")
            names.add(plugin.name)
        self.tools = ToolRegistry(tool for plugin in self._plugins for tool in plugin.tools)
        self.policies = tuple(p.tool_policy for p in self._plugins if p.tool_policy is not None)

    def scoped(self, additions: Iterable[Plugin]) -> PluginSet:
        # Never patch a shared runtime, even temporarily across an await.
        extra = tuple(additions)
        return PluginSet((*self._plugins, *extra)) if extra else self

    def emit(self, event: Event) -> None:
        for plugin in self._plugins:
            if plugin.on_event is None:
                continue
            try:
                plugin.on_event(event)
            except (Exception, asyncio.CancelledError):
                # No await here: a listener throwing CancelledError is not task cancellation.
                logger.exception("observer failed: %s", plugin.name)

"""Explicit, instance-local contributions. No discovery or global registry."""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from types import MappingProxyType

from .contracts import Tool
from .events import Event, Observer

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Plugin:
    """A trusted bundle of tools and an optional, non-blocking observer."""

    name: str
    tools: tuple[Tool, ...] = ()
    on_event: Observer | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("plugin name is required")
        object.__setattr__(self, "tools", tuple(self.tools))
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
        tools: dict[str, Tool] = {}
        for plugin in self._plugins:
            if plugin.name in names:
                raise ValueError(f"duplicate plugin: {plugin.name}")
            names.add(plugin.name)
            for tool in plugin.tools:
                name = tool.spec.name
                if not name.strip() or not callable(tool.execute):
                    raise ValueError("tool requires a name and executor")
                if name in tools:
                    raise ValueError(f"duplicate tool: {name}")
                tools[name] = tool
        self.tools = MappingProxyType(tools)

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

"""Explicit plugin declarations and the short-lived registration API."""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, TypeAlias, TypeVar, get_args

from ..contracts import BeforeModel
from ..events import Event, Observer
from ..tools import Tool, ToolPolicy

logger = logging.getLogger(__name__)
_E = TypeVar("_E", bound=Event)
Setup: TypeAlias = Callable[["PluginContext"], None | Awaitable[None]]
Cleanup: TypeAlias = Callable[[], None | Awaitable[None]]


def _check_observer(handler: Callable[..., object]) -> None:
    for fn in (handler, type(handler).__call__):
        if (
            not callable(fn)
            or inspect.iscoroutinefunction(fn)
            or inspect.isasyncgenfunction(fn)
            or inspect.isgeneratorfunction(fn)
        ):
            raise TypeError("event observer must be a synchronous callback")


@dataclass(frozen=True, slots=True)
class Plugin:
    """Tools and policies are known before setup, so discovery never starts resources."""

    name: str
    tools: tuple[Tool[Any], ...] = ()
    on_event: Observer | None = None
    tool_policy: ToolPolicy | None = None
    before_model: BeforeModel | None = None
    setup: Setup | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("plugin name is required")
        object.__setattr__(self, "tools", tuple(self.tools))
        for name in ("tool_policy", "before_model", "setup"):
            callback = getattr(self, name)
            if callback is not None and not callable(callback):
                raise TypeError(f"{name} must be callable")
        if self.on_event is not None:
            _check_observer(self.on_event)


class PluginContext:
    """One activation. Register listeners, context providers and disposers during setup."""

    def __init__(self, plugin: Plugin, run_id: str | None) -> None:
        self.name = plugin.name
        self.run_id = run_id  # None for a runtime-wide binding.
        self._sealed = False
        self._listeners: list[Observer] = []
        self._hooks: list[BeforeModel] = []
        self._cleanup = AsyncExitStack()
        if plugin.on_event is not None:
            self._listeners.append(plugin.on_event)
        if plugin.before_model is not None:
            self._hooks.append(plugin.before_model)

    async def _setup(self, setup: Setup | None) -> None:
        try:
            if setup is not None:
                result: object = setup(self)
                if inspect.isawaitable(result):
                    result = await result
                # A cancelled initialization must never publish a partial binding,
                # even if an awaited adapter caught CancelledError and returned.
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise asyncio.CancelledError
                if result is not None:
                    raise TypeError("plugin setup must register cleanup with on_close")
        finally:
            self._sealed = True

    def _check_open(self) -> None:
        if self._sealed:
            raise RuntimeError("plugin registration is only allowed during setup")

    def on(self, event_type: type[_E], handler: Callable[[_E], None]) -> None:
        """Observe only one event type. Results never participate in execution."""
        self._check_open()
        if event_type not in get_args(Event):
            raise TypeError("expected a runtime event type")
        _check_observer(handler)

        def dispatch(event: Event) -> None:
            if isinstance(event, event_type):
                handler(event)

        self._listeners.append(dispatch)

    def before_model(self, hook: BeforeModel) -> None:
        self._check_open()
        if not callable(hook):
            raise TypeError("before_model must be callable")
        self._hooks.append(hook)

    def on_close(self, callback: Cleanup) -> None:
        """Register immediately after acquisition, including for partial setup rollback."""
        self._check_open()
        if not callable(callback):
            raise TypeError("cleanup must be callable")
        self._cleanup.push_async_callback(self._dispose, callback)

    def _emit(self, event: Event) -> None:
        for listener in self._listeners:
            try:
                listener(event)
            except (Exception, asyncio.CancelledError):
                # Synchronous listeners cannot deliver task cancellation.
                logger.exception("observer failed: %s", self.name)

    async def _close(self) -> None:
        self._listeners.clear()
        self._hooks.clear()
        await self._cleanup.aclose()

    async def _dispose(self, callback: Cleanup) -> None:
        try:
            result = callback()
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            logger.exception("plugin cleanup cancelled: %s", self.name)
        except Exception:
            logger.exception("plugin cleanup failed: %s", self.name)

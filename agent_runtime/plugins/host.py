"""Plugin lifetimes on one event loop. Never await a callback during a membership change."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar

from ..contracts import BeforeModel
from ..events import Event
from ..tools.registry import ToolRegistry
from .api import Plugin, PluginContext


class _Binding:
    """One activation shared by its owner and any runs that pinned it."""

    def __init__(self, plugin: Plugin) -> None:
        if not isinstance(plugin, Plugin):
            raise TypeError("expected a Plugin")
        self.plugin = plugin
        self.context: PluginContext
        self._users = 0

    def pin(self, stack: AsyncExitStack) -> None:
        self._users += 1
        stack.push_async_callback(self.release)

    async def open(self, stack: AsyncExitStack, run_id: str | None = None) -> None:
        self.context = PluginContext(self.plugin, run_id)
        self.pin(stack)  # Roll back even if setup fails halfway through.
        await self.context._setup(self.plugin.setup)

    async def release(self) -> None:
        self._users -= 1
        if not self._users:
            await self.context._close()


class PluginSet:
    """Ordered inventory snapshot. Planning and tool discovery never call setup."""

    def __init__(self, bindings: Iterable[_Binding]) -> None:
        self.bindings = tuple(bindings)
        names: set[str] = set()
        for binding in self.bindings:
            name = binding.plugin.name
            if name in names:
                raise ValueError(f"duplicate plugin: {name}")
            names.add(name)
        self.tools = ToolRegistry(tool for b in self.bindings for tool in b.plugin.tools)
        self.policies = tuple(
            b.plugin.tool_policy for b in self.bindings if b.plugin.tool_policy is not None
        )

    @property
    def hooks(self) -> tuple[BeforeModel, ...]:
        return tuple(hook for b in self.bindings for hook in b.context._hooks)

    def emit(self, event: Event) -> Event:
        for binding in self.bindings:
            binding.context._emit(event)
        return event


class PluginHost:
    def __init__(self, plugins: Iterable[Plugin]) -> None:
        self._root = PluginSet(_Binding(p) for p in plugins)
        self._pending: set[_Binding] = set()
        self._startup = asyncio.Lock()
        self._starting = ContextVar("starting_plugins", default=False)
        self._ready = False
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("runtime is closed")

    def preview(self, additions: Iterable[Plugin]) -> PluginSet:
        self._ensure_open()
        extra = tuple(_Binding(p) for p in additions)
        return PluginSet((*self._root.bindings, *extra)) if extra else self._root

    async def start(self) -> None:
        self._ensure_open()
        if self._ready:
            return
        if self._starting.get():
            raise RuntimeError("cannot re-enter this runtime during plugin startup")
        async with self._startup:
            self._ensure_open()
            if self._ready:
                return
            token = self._starting.set(True)
            try:
                async with AsyncExitStack() as rollback:
                    for binding in self._root.bindings:
                        await binding.open(rollback)
                        self._ensure_open()
                    rollback.pop_all()  # Ownership transfers to the runtime.
                    self._ready = True
            finally:
                self._starting.reset(token)

    @asynccontextmanager
    async def mount(self, plugin: Plugin) -> AsyncIterator[None]:
        self._ensure_open()
        binding = _Binding(plugin)
        # Reserve names before setup. Runs still see the old, complete inventory.
        PluginSet((*self._root.bindings, *self._pending, binding))
        self._pending.add(binding)
        try:
            await self.start()
            async with AsyncExitStack() as rollback:
                await binding.open(rollback)
                self._ensure_open()
                self._root = PluginSet((*self._root.bindings, binding))
                rollback.pop_all()
        finally:
            self._pending.remove(binding)
        try:
            yield
        finally:
            if not self._closed:  # aclose() may already have released the owner.
                self._root = PluginSet(b for b in self._root.bindings if b is not binding)
                await binding.release()

    @asynccontextmanager
    async def run(self, run_id: str, additions: Iterable[Plugin]) -> AsyncIterator[PluginSet]:
        extra = tuple(additions)
        if not self._ready and extra:
            self.preview(extra)  # Reject conflicts before lazy initialization.
        await self.start()
        plan = self.preview(extra)
        shared = self._root.bindings
        async with AsyncExitStack() as leases:
            for binding in shared:
                binding.pin(leases)
            # Pin every shared binding before the first request-local await.
            for binding in plan.bindings[len(shared):]:
                await binding.open(leases, run_id)
            yield plan

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        root, self._root = self._root, PluginSet(())
        if self._ready:
            async with AsyncExitStack() as cleanup:
                for binding in root.bindings:
                    cleanup.push_async_callback(binding.release)

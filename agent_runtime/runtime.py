"""Host entry points. Streaming is the sole execution path."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterable
from contextlib import AbstractAsyncContextManager, aclosing
from typing import Self
from uuid import uuid4

from .contracts import Model, Reply, StreamingModel
from .events import Event, MessageAdded, RunEnded, RunStarted
from .loop import run_loop
from .model import ModelExecutor
from .plugins import Plugin
from .plugins.host import PluginHost
from .tools import ToolApprover, ToolSpec
from .tools.execution import ToolExecutor


class AgentRuntime:
    def __init__(
        self,
        model: Model | StreamingModel,
        *,
        plugins: Iterable[Plugin] = (),
        max_steps: int = 8,
        approve_tool: ToolApprover | None = None,
    ) -> None:
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if approve_tool is not None and not callable(approve_tool):
            raise TypeError("approve_tool must be callable")
        self._approve_tool = approve_tool
        self._model = model
        self._max_steps = max_steps
        self._plugins = PluginHost(plugins)

    async def __aenter__(self) -> Self:
        await self._plugins.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stop accepting runs. Already-started runs retain their plugin bindings."""
        await self._plugins.aclose()

    def mount(self, plugin: Plugin) -> AbstractAsyncContextManager[None]:
        """Temporarily install for all runs starting inside the asynchronous scope."""
        return self._plugins.mount(plugin)

    def tool_specs(self, *, plugins: Iterable[Plugin] = ()) -> tuple[ToolSpec, ...]:
        """Preview the model-visible inventory without running plugin setup."""
        return self._plugins.preview(plugins).tools.specs

    async def run(self, prompt: str, *, plugins: Iterable[Plugin] = ()) -> Reply:
        """Drain the same stream as a UI, collecting only the committed reply."""
        reply = None
        async for event in self.stream(prompt, plugins=plugins):
            if isinstance(event, MessageAdded) and isinstance(event.message, Reply):
                reply = event.message
        if reply is None:
            raise RuntimeError("run ended without a reply")
        return reply

    async def stream(
        self, prompt: str, *, plugins: Iterable[Plugin] = ()
    ) -> AsyncGenerator[Event, None]:
        """Pull events in order. When stopping early, explicitly close the iterator."""
        run_id = uuid4().hex
        failure: Exception | None = None
        async with self._plugins.run(run_id, plugins) as scope:
            steps = run_loop(
                prompt,
                run_id=run_id,
                model=ModelExecutor(self._model, scope.hooks),
                tools=ToolExecutor(scope.tools, scope.policies, self._approve_tool),
                max_steps=self._max_steps,
            )
            committed = False
            async with aclosing(steps):
                try:
                    yield scope.emit(RunStarted(run_id))
                    async for event in steps:
                        if isinstance(event, MessageAdded) and isinstance(event.message, Reply):
                            committed = True
                        yield scope.emit(event)
                except (asyncio.CancelledError, GeneratorExit):
                    # No consumer remains. A delivered reply is already final.
                    scope.emit(RunEnded(run_id, "completed" if committed else "cancelled"))
                    raise
                except Exception as exc:  # noqa: BLE001 - re-raise after terminal delivery.
                    failure = exc
            end = scope.emit(
                RunEnded(run_id, "failed", type(failure).__name__)
                if failure is not None else RunEnded(run_id, "completed")
            )
        # Release local resources before the caller can stop at the terminal event.
        yield end
        if failure is not None:
            raise failure

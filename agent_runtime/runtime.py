"""Host entry points. Streaming is the sole execution path."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterable
from contextlib import aclosing
from uuid import uuid4

from .contracts import Model, Reply, StreamingModel
from .events import Event, MessageAdded, RunEnded, RunStarted
from .loop import run_loop
from .plugins import Plugin, PluginSet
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
        self._plugins = PluginSet(plugins)

    def tool_specs(self, *, plugins: Iterable[Plugin] = ()) -> tuple[ToolSpec, ...]:
        """Preview the model-visible inventory, without executors or policy callbacks."""
        return self._plugins.scoped(plugins).tools.specs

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
        scope = self._plugins.scoped(plugins)
        run_id = uuid4().hex

        def publish(event: Event) -> Event:
            scope.emit(event)
            return event

        steps = run_loop(
            prompt,
            run_id=run_id,
            model=self._model,
            tools=ToolExecutor(scope.tools, scope.policies, self._approve_tool),
            max_steps=self._max_steps,
        )
        committed = False
        # Keep aclose outside the error-to-event conversion: an upstream cleanup
        # error must never make this generator yield while the caller is closing it.
        async with aclosing(steps):
            try:
                yield publish(RunStarted(run_id))
                async for event in steps:
                    if isinstance(event, MessageAdded) and isinstance(event.message, Reply):
                        committed = True
                    yield publish(event)
            except (asyncio.CancelledError, GeneratorExit):
                # There is no consumer left. A delivered reply is already final.
                publish(RunEnded(run_id, "completed" if committed else "cancelled"))
                raise
            except Exception as exc:
                yield publish(RunEnded(run_id, "failed", type(exc).__name__))
                raise
        yield publish(RunEnded(run_id, "completed"))

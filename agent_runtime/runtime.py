"""Host API: bind a run, report its lifecycle and propagate the original outcome."""
from __future__ import annotations

import asyncio
from collections.abc import Iterable
from uuid import uuid4

from .contracts import Model, Reply
from .events import MessageAdded, RunEnded, RunStarted
from .loop import run_loop
from .plugins import Plugin, PluginSet


class AgentRuntime:
    def __init__(
        self, model: Model, *, plugins: Iterable[Plugin] = (), max_steps: int = 8
    ) -> None:
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self._model = model
        self._max_steps = max_steps
        self._plugins = PluginSet(plugins)

    async def run(self, prompt: str, *, plugins: Iterable[Plugin] = ()) -> Reply:
        """Run with a fresh history. Additional plugins exist only for this invocation."""
        scope = self._plugins.scoped(plugins)
        run_id = uuid4().hex
        scope.emit(RunStarted(run_id))
        try:
            reply = await run_loop(
                prompt,
                model=self._model,
                tools=scope.tools,
                max_steps=self._max_steps,
                on_message=lambda message: scope.emit(MessageAdded(run_id, message)),
            )
        except asyncio.CancelledError:
            scope.emit(RunEnded(run_id, "cancelled"))
            raise
        except Exception as exc:
            scope.emit(RunEnded(run_id, "failed", type(exc).__name__))
            raise
        scope.emit(RunEnded(run_id, "completed"))
        return reply

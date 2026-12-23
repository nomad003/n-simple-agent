"""Host entry points. Streaming is the sole execution path."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterable
from contextlib import AbstractAsyncContextManager, aclosing
from typing import Self, overload

from .context import ContextBuilder
from .contracts import Model, Reply, StreamingModel
from .events import Event, MessageAdded, RunEnded, RunStarted
from .loop import run_loop
from .model import ModelExecutor
from .plugins import Plugin
from .plugins.host import PluginHost
from .session import PendingApproval, Session
from .session.turn import Turn
from .tools import ToolApprover, ToolDenied, ToolSpec
from .tools.execution import ApprovalPaused, ToolExecutor


class AgentRuntime:
    def __init__(
        self,
        model: Model | StreamingModel,
        *,
        plugins: Iterable[Plugin] = (),
        max_steps: int = 8,
        approve_tool: ToolApprover | None = None,
        context: ContextBuilder | None = None,
    ) -> None:
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if approve_tool is not None and not callable(approve_tool):
            raise TypeError("approve_tool must be callable")
        if context is not None and not isinstance(context, ContextBuilder):
            raise TypeError("context must be a ContextBuilder")
        self._context = context or ContextBuilder()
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

    @overload
    async def run(
        self, prompt: str, *, session: None = None, plugins: Iterable[Plugin] = ()
    ) -> Reply: ...

    @overload
    async def run(
        self, prompt: str | PendingApproval, *, session: Session, plugins: Iterable[Plugin] = ()
    ) -> Reply | PendingApproval: ...

    async def run(
        self,
        prompt: str | PendingApproval,
        *,
        session: Session | None = None,
        plugins: Iterable[Plugin] = (),
    ) -> Reply | PendingApproval:
        """Drain the public stream, returning a committed reply or a persisted pause."""
        reply = None
        async for event in self.stream(prompt, session=session, plugins=plugins):
            if isinstance(event, MessageAdded) and isinstance(event.message, Reply):
                reply = event.message
        if reply is not None:
            return reply
        if session is not None and session.pending is not None:
            return session.pending
        raise RuntimeError("run ended without a reply")

    async def stream(
        self,
        prompt: str | PendingApproval,
        *,
        session: Session | None = None,
        plugins: Iterable[Plugin] = (),
    ) -> AsyncGenerator[Event, None]:
        """Pull events in order. Close early exits explicitly with contextlib.aclosing."""
        failure: Exception | None = None
        with Turn.bind(prompt, session, self._max_steps) as turn:
            run_id = turn.run_id
            async with self._plugins.run(run_id, plugins) as scope:
                steps = run_loop(
                    turn.messages, run_id=run_id,
                    model=ModelExecutor(self._model, scope.hooks, self._context),
                    tools=ToolExecutor(
                        scope.tools, scope.policies, self._approve_tool, turn, turn.prior_calls,
                    ),
                    max_steps=turn.max_steps, first_step=len(turn.prior_calls) + 1,
                )
                await turn.start()
                committed = False
                async with aclosing(steps):
                    try:
                        yield scope.emit(RunStarted(run_id))
                        async for event in steps:
                            if isinstance(event, MessageAdded):
                                await turn.record(event.message)
                                committed = isinstance(event.message, Reply)
                            yield scope.emit(event)
                    except ApprovalPaused:
                        end = RunEnded(run_id, "waiting_approval")
                    except (asyncio.CancelledError, GeneratorExit) as exc:
                        if not committed:
                            await turn.abort("cancelled", exc)
                        scope.emit(RunEnded(run_id, "completed" if committed else "cancelled"))
                        raise
                    except Exception as exc:  # noqa: BLE001 - re-raise after terminal delivery.
                        rejected = isinstance(exc, ToolDenied) and turn.waiting
                        await turn.abort("rejected" if rejected else "failed", exc)
                        failure = exc
                        end = RunEnded(run_id, "failed", type(exc).__name__)
                    else:
                        end = RunEnded(run_id, "completed")
                scope.emit(end)
        # Release plugin resources and the session lease before terminal delivery.
        yield end
        if failure is not None:
            raise failure

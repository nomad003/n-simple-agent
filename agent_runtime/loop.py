"""One model/tool loop, starting at user input or an outstanding tool proposal."""
from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing

from .contracts import Message, ModelContext, Reply, TextChunk, ToolCall, UserMessage
from .events import MessageAdded, StepEvent, TextDelta
from .model import ModelExecutor
from .tools.execution import ToolExecutor


class StepLimitExceeded(RuntimeError):
    """A tool call would leave no model step to consume its result."""


async def run_loop(
    messages: tuple[Message, ...],
    *,
    run_id: str,
    model: ModelExecutor,
    tools: ToolExecutor,
    max_steps: int,
    first_step: int,
) -> AsyncGenerator[StepEvent, None]:
    history = list(messages)
    if isinstance(history[-1], UserMessage):
        yield MessageAdded(run_id, history[-1])
    for step in range(first_step, max_steps + 1):
        action = history[-1]
        if not isinstance(action, ToolCall):
            available = tools.specs if step < max_steps else ()
            context = ModelContext(run_id, step, tuple(history), available)
            async with aclosing(model.stream(context)) as parts:
                async for part in parts:
                    if isinstance(part, TextChunk):
                        yield TextDelta(run_id, step, part.text)
                    elif isinstance(part, Reply):
                        yield MessageAdded(run_id, part)
                        return
                    else:
                        action = part
        # Resumed and live calls pass through exactly the same executor.
        if not isinstance(action, ToolCall):
            raise TypeError("model step produced no action")
        if step == max_steps:
            raise StepLimitExceeded(f"model step limit reached: {max_steps}")
        async with aclosing(tools.invoke(run_id, action)) as events:
            async for event in events:
                if isinstance(event, MessageAdded):
                    history.append(event.message)
                yield event

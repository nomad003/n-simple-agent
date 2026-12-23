"""One pull-driven model/tool loop. No plugin, permission or transport branches."""
from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing

from .contracts import Message, ModelContext, Reply, TextChunk, UserMessage
from .events import MessageAdded, StepEvent, TextDelta
from .model import ModelExecutor
from .tools.execution import ToolExecutor


class StepLimitExceeded(RuntimeError):
    """A tool call would leave no model step to consume its result."""


async def run_loop(
    prompt: str,
    *,
    run_id: str,
    model: ModelExecutor,
    tools: ToolExecutor,
    max_steps: int,
) -> AsyncGenerator[StepEvent, None]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be non-empty text")
    history: list[Message] = [UserMessage(prompt)]
    yield MessageAdded(run_id, history[0])
    for step in range(1, max_steps + 1):
        # Reserve the last model call for an answer, not another side effect.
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
                    if step == max_steps:
                        raise StepLimitExceeded(f"model step limit reached: {max_steps}")
                    async with aclosing(tools.invoke(run_id, part)) as events:
                        async for event in events:
                            if isinstance(event, MessageAdded):
                                history.append(event.message)
                            yield event

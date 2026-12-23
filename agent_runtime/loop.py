"""One pull-driven model/tool loop. No plugin discovery, session or transport."""
from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing

from .contracts import (
    Message,
    Model,
    Reply,
    StreamingModel,
    TextChunk,
    Tool,
    ToolCall,
    ToolResult,
    UserMessage,
)
from .events import MessageAdded, TextDelta
from .model import stream_step


class StepLimitExceeded(RuntimeError):
    """A tool call would leave no model step to consume its result."""


async def run_loop(
    prompt: str,
    *,
    run_id: str,
    model: Model | StreamingModel,
    tools: Mapping[str, Tool],
    max_steps: int,
) -> AsyncGenerator[MessageAdded | TextDelta, None]:
    history: list[Message] = []
    seen_calls: set[str] = set()
    specs = tuple(tool.spec for tool in tools.values())

    def append(message: Message) -> MessageAdded:
        history.append(message)
        return MessageAdded(run_id, message)

    def resolve(call: ToolCall, step: int) -> Tool:
        if call.call_id in seen_calls:
            raise ValueError(f"duplicate tool call id: {call.call_id}")
        if step == max_steps:
            raise StepLimitExceeded(f"model step limit reached: {max_steps}")
        if call.name not in tools:
            raise ValueError(f"unknown tool: {call.name}")
        seen_calls.add(call.call_id)
        return tools[call.name]

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be non-empty text")
    yield append(UserMessage(prompt))
    for step in range(1, max_steps + 1):
        # Reserve the last model call for an answer, not another side effect.
        parts = stream_step(model, tuple(history), specs if step < max_steps else ())
        async with aclosing(parts):
            async for part in parts:
                if isinstance(part, TextChunk):
                    yield TextDelta(run_id, step, part.text)
                    continue
                if isinstance(part, Reply):
                    yield append(part)
                    return

                tool = resolve(part, step)
                yield append(part)
                output = await tool.execute(part.argument)
                if not isinstance(output, str):
                    raise TypeError("tool result must be text")
                yield append(ToolResult(part.call_id, output))

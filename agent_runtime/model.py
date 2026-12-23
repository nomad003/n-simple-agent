"""Prepare one model request, then validate the entire stream before dispatch."""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from .contracts import (
    BeforeModel,
    Message,
    Model,
    ModelContext,
    ModelOutput,
    ModelProtocolError,
    Reply,
    StreamingModel,
    SystemMessage,
    TextChunk,
    ToolCall,
)


@dataclass(frozen=True, slots=True)
class ModelExecutor:
    adapter: Model | StreamingModel
    hooks: tuple[BeforeModel, ...]

    async def _prepare(self, context: ModelContext) -> tuple[Message, ...]:
        # Every hook sees the same actual history, never another hook's additions.
        prefix: list[SystemMessage] = []
        task = asyncio.current_task()
        for hook in self.hooks:
            addition = hook(context)
            if inspect.isawaitable(addition):
                addition = await addition
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
            if addition is not None:
                if not isinstance(addition, SystemMessage):
                    raise TypeError("before_model must return SystemMessage or None")
                prefix.append(addition)
        return (*prefix, *context.messages) if prefix else context.messages

    async def stream(self, context: ModelContext) -> AsyncGenerator[ModelOutput, None]:
        messages = await self._prepare(context)
        if isinstance(self.adapter, StreamingModel):
            action = None
            source = self.adapter.stream(messages, context.tools)
            try:
                async for item in source:
                    if action is not None:
                        raise ModelProtocolError("model produced output after its final action")
                    if isinstance(item, TextChunk):
                        if not isinstance(item.text, str) or not item.text:
                            raise ModelProtocolError("text chunk must be non-empty text")
                        yield item
                    elif isinstance(item, (Reply, ToolCall)):
                        action = item
                    else:
                        raise ModelProtocolError("expected TextChunk, Reply or ToolCall")
            finally:
                close = getattr(source, "aclose", None)
                if close is not None:
                    await close()
            if action is None:
                raise ModelProtocolError("model stream ended without a final action")
        else:
            action = await self.adapter.complete(messages, context.tools)

        if isinstance(action, Reply):
            if not isinstance(action.text, str) or not action.text.strip():
                raise ModelProtocolError("model returned an empty reply")
        elif isinstance(action, ToolCall):
            if not isinstance(action.call_id, str) or not action.call_id.strip():
                raise ModelProtocolError("tool call requires an id")
            if not isinstance(action.name, str) or not action.name.strip():
                raise ModelProtocolError("tool call requires a name")
        else:
            raise ModelProtocolError("model must return Reply or ToolCall")
        # EOF and cleanup both succeeded. Only now can the loop act on the result.
        yield action

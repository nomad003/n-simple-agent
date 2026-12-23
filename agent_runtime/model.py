"""Prepare one model request, then validate the entire stream before dispatch."""
from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import dataclass

from .context import ContextBuilder
from .contracts import (
    BeforeModel,
    Model,
    ModelContext,
    ModelProtocolError,
    Reply,
    StreamingModel,
    TextChunk,
    ToolCall,
)
from .events import ContextPrepared, TextDelta


@dataclass(frozen=True, slots=True)
class ModelExecutor:
    adapter: Model | StreamingModel
    hooks: tuple[BeforeModel, ...]
    builder: ContextBuilder

    async def stream(
        self, context: ModelContext,
    ) -> AsyncGenerator[ContextPrepared | TextDelta | Reply | ToolCall, None]:
        plan = await self.builder.build(context, hooks=self.hooks)
        if plan.report is not None:
            yield plan.report
        if isinstance(self.adapter, StreamingModel):
            action = None
            source = self.adapter.stream(plan.messages, plan.tools)
            try:
                async for item in source:
                    if action is not None:
                        raise ModelProtocolError("model produced output after its final action")
                    if isinstance(item, TextChunk):
                        if not isinstance(item.text, str) or not item.text:
                            raise ModelProtocolError("text chunk must be non-empty text")
                        yield TextDelta(context.run_id, context.step, item.text)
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
            action = await self.adapter.complete(plan.messages, plan.tools)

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

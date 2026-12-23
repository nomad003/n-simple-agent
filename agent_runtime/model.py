"""Normalize one model call; never release a tool call from a broken stream."""
from __future__ import annotations

from collections.abc import AsyncGenerator

from .contracts import (
    Message,
    Model,
    ModelOutput,
    Reply,
    StreamingModel,
    TextChunk,
    ToolCall,
    ToolSpec,
)


class ModelProtocolError(ValueError):
    """The model did not provide one well-formed terminal action."""


async def stream_step(
    model: Model | StreamingModel,
    messages: tuple[Message, ...],
    tools: tuple[ToolSpec, ...],
) -> AsyncGenerator[ModelOutput, None]:
    if isinstance(model, StreamingModel):
        action = None
        source = model.stream(messages, tools)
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
        action = await model.complete(messages, tools)

    if isinstance(action, Reply):
        if not isinstance(action.text, str) or not action.text.strip():
            raise ModelProtocolError("model returned an empty reply")
    elif isinstance(action, ToolCall):
        if not isinstance(action.call_id, str) or not action.call_id.strip():
            raise ModelProtocolError("tool call requires an id")
        if not isinstance(action.name, str) or not action.name.strip():
            raise ModelProtocolError("tool call requires a name")
        if not isinstance(action.argument, str):
            raise ModelProtocolError("tool argument must be text")
    else:
        raise ModelProtocolError("model must return Reply or ToolCall")
    # EOF and cleanup both succeeded. Only now can the loop act on the result.
    yield action

"""Values shared with model adapters. No executable tool or live run is exposed."""
from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class UserMessage:
    text: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    argument: str


@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    text: str


@dataclass(frozen=True, slots=True)
class Reply:
    text: str


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str


@dataclass(frozen=True, slots=True)
class Tool:
    spec: ToolSpec
    execute: Callable[[str], Awaitable[str]]


@dataclass(frozen=True, slots=True)
class TextChunk:
    """Incremental preview, never a message in the conversation."""

    text: str


Message = UserMessage | ToolCall | ToolResult | Reply
ModelOutput = TextChunk | ToolCall | Reply


@runtime_checkable
class StreamingModel(Protocol):
    def stream(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]
    ) -> AsyncIterator[ModelOutput]:
        """Yield zero or more TextChunks, then exactly one complete Reply or ToolCall."""
        ...


class Model(Protocol):
    """Single-response adapter for models without native streaming."""

    async def complete(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]
    ) -> Reply | ToolCall:
        """Propose one tool call or provide the final answer for this run."""
        ...

"""Values shared with model adapters. No executable tool or live run is exposed."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol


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


Message = UserMessage | ToolCall | ToolResult | Reply


class Model(Protocol):
    async def complete(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]
    ) -> Reply | ToolCall:
        """Propose one tool call or provide the final answer for this run."""
        ...

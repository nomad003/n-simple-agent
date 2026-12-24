"""Identical scripted inputs, tool effects and observation points for both runtimes."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal, Protocol

Mode = Literal["reply", "tool", "approval", "preview", "failure", "cancel", "budget", "observer"]
INPUT_LIMIT = 4096
PROMPT = "runtime-000000"
PREFIX = "answer: "
OWNER = "benchmark"
STEPS = 4
TOOL = "mirror"
DESCRIPTION = "Return the text in reverse order."
SCHEMA = {
    "type": "object", "properties": {"text": {"type": "string"}},
    "required": ["text"], "additionalProperties": False,
}


class CorruptedLog(RuntimeError):
    """An adapter rejected an already-repaired log on the second replay."""


class InjectedFailure(RuntimeError):
    """Only this exception counts as propagation of the injected provider failure."""


class Script:
    """No environment, network, trace or shared response queue. Each answer uses actual input."""

    def __init__(self, mode: Mode) -> None:
        self.mode = mode
        self.use_tool = mode in ("tool", "approval")
        self.calls = self.closed = self.active = self.peak_active = 0
        self.executions = self.observations = 0
        self.argument = ""
        self.visible: tuple[str, ...] = ()
        self.blocked = asyncio.Event()

    async def model(
        self, messages: tuple[str, ...], *, tool_result: bool,
    ) -> AsyncGenerator[tuple[str, str], None]:
        self.calls += 1
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        self.visible = messages
        try:
            await asyncio.sleep(0)  # Force overlap without adding a synthetic network delay.
            if self.use_tool and not tool_result:
                yield "call", messages[-1]
                return
            if self.mode == "preview":
                yield "delta", "draft"
                yield "reply", "committed"
                return
            yield "delta", PREFIX
            if self.mode == "failure":
                raise InjectedFailure("injected error after first delta")
            if self.mode == "cancel":
                self.blocked.set()
                await asyncio.Event().wait()
            text = json.loads(messages[-1])["output"] if tool_result else messages[-1]
            yield "delta", text
            yield "reply", PREFIX + text
        finally:
            self.active -= 1
            self.closed += 1

    def observe(self, event: object) -> None:
        self.observations += 1
        raise RuntimeError("injected observer failure")

    def execute(self, text: str) -> str:
        # Count the actual host effect, not a model proposal or an event about it.
        self.executions += 1
        self.argument = text
        return text[::-1]


@dataclass(slots=True)
class Sample:
    prompt: str = PROMPT
    stop_at_delta: bool = False
    first_ns: int = 0
    chunks: list[str] = field(default_factory=list)
    events: list[str] | None = None
    status: str = ""
    reply: str = ""

    def delta(self, text: str) -> None:
        if not self.chunks:
            self.first_ns = perf_counter_ns()
        self.chunks.append(text)


@dataclass(frozen=True)
class Answer:
    session_id: str
    status: str
    reply: str | None
    proposal: object = None


@dataclass(frozen=True)
class Conversation:
    ask: Callable[[str, str], Awaitable[Answer]]
    history: Callable[[str, str], Awaitable[tuple[str, ...] | None]]
    decide: Callable[[Answer, bool], Awaitable[Answer]]


Run = Callable[[Sample], Coroutine[Any, Any, None]]


class Adapter(Protocol):
    def agent(self, script: Script) -> AbstractAsyncContextManager[Run]: ...

    def chat(self, script: Script, root: Path) -> AbstractAsyncContextManager[Conversation]: ...

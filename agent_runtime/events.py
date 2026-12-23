"""Read-only observations. Returning a value never changes a run."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .contracts import Message, ToolCall


@dataclass(frozen=True, slots=True)
class RunStarted:
    run_id: str


@dataclass(frozen=True, slots=True)
class MessageAdded:
    run_id: str
    message: Message


@dataclass(frozen=True, slots=True)
class ContextPrepared:
    """One budgeted request. Deliberately contains counts only, not model inputs."""

    run_id: str
    step: int
    input_limit: int
    input_tokens: int
    tool_schema_tokens: int
    kept_turns: int
    dropped_turns: int
    dropped_notes: int
    truncated_results: int
    summary_tokens: int
    summary_failed: bool


@dataclass(frozen=True, slots=True)
class TextDelta:
    """Live text for one model step, not part of committed history."""

    run_id: str
    step: int
    text: str


@dataclass(frozen=True, slots=True)
class ToolApprovalRequested:
    """This exact proposal requires a host decision, not an observer vote."""

    run_id: str
    call: ToolCall


@dataclass(frozen=True, slots=True)
class RunEnded:
    run_id: str
    status: Literal["completed", "failed", "cancelled", "waiting_approval"]
    error_type: str = ""


StepEvent = MessageAdded | ContextPrepared | TextDelta | ToolApprovalRequested
Event = RunStarted | StepEvent | RunEnded
Observer = Callable[[Event], None]

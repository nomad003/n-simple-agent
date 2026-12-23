"""Optional compression of omitted, completed turns into reference data only."""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import TypeAlias

from ..contracts import ContextNote, Message, Reply, ToolCall, UserMessage
from .budget import ContextBudget

Summarizer: TypeAlias = Callable[[tuple[Message, ...], int], str | None | Awaitable[str | None]]
_LABEL = "Earlier conversation summary:\n"


def extractive_summary(messages: tuple[Message, ...], max_tokens: int) -> str:
    """Offline excerpts in chronological order; omit tool arguments and raw results."""
    lines: list[str] = []
    remaining = max_tokens * 3  # Bound work; the builder checks the rendered cost.
    for message in messages:
        if isinstance(message, UserMessage):
            line = f"Q: {message.text[:120]}"
        elif isinstance(message, Reply):
            line = f"A: {message.text[:160]}"
        elif isinstance(message, ToolCall):
            line = f"Tool: {message.name}"
        else:
            continue
        lines.append(" ".join(line.split()))
        remaining -= len(line)
        if remaining <= 0:
            break
    return "\n".join(lines)


async def summarize_prefix(
    summarize: Summarizer, groups: list[tuple[Message, ...]], limit: int, budget: ContextBudget,
) -> tuple[tuple[ContextNote, ...], bool]:
    """Return a bounded reference or fall back to trimming. Never swallow cancellation."""
    room = limit - budget.measure(ContextNote(_LABEL))
    if room <= 0:
        return (), False
    messages = tuple(message for group in groups for message in group)
    try:
        result = summarize(messages, room)
        if inspect.isawaitable(result):
            result = await result
    except Exception:  # noqa: BLE001 - optional summary failure is reported, not a run failure.
        result = None
        failed = True
    else:
        failed = False
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError
    if result is None:
        return (), failed
    if not isinstance(result, str):
        raise TypeError("summarize must return text or None")
    text = budget.shorten(result.strip(), room)
    if not text or text == "…":
        return (), False
    note = ContextNote(_LABEL + text)
    # A tokenizer need not be additive across the label/content boundary.
    return ((note,) if budget.measure(note) <= limit else ()), False

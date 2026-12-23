"""Project one immutable step into model input. Neither history nor tools are edited."""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass

from ..contracts import (
    BeforeModel,
    ContextNote,
    Message,
    ModelContext,
    Reply,
    SystemMessage,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from ..events import ContextPrepared
from .budget import ContextBudget, ContextOverflow
from .summary import Summarizer, summarize_prefix


@dataclass(frozen=True, slots=True)
class ContextPlan:
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]
    report: ContextPrepared | None


def _turns(messages: tuple[Message, ...]) -> list[tuple[Message, ...]]:
    """Split at typed reply boundaries, never at a tool message or a text delimiter."""
    groups = []
    start = 0
    for index, message in enumerate(messages):
        if index == start:
            if not isinstance(message, UserMessage):
                raise ValueError("each turn must start with a user message")
        elif isinstance(previous := messages[index - 1], ToolCall):
            if not isinstance(message, ToolResult) or message.call_id != previous.call_id:
                raise ValueError("tool call requires its matching result")
        elif isinstance(message, Reply):
            groups.append(messages[start:index + 1])
            start = index + 1
        elif not isinstance(message, ToolCall):
            raise ValueError("unexpected message inside turn")
    if start == len(messages) or isinstance(messages[-1], ToolCall):
        raise ValueError("model input requires a current request and settled tool calls")
    groups.append(messages[start:])
    return groups


def _fit_current(
    messages: tuple[Message, ...], budget: ContextBudget, fixed: int,
) -> tuple[Message, ...]:
    """Only shorten result text, oldest first. Keep the entire current request and all IDs."""
    required = fixed + sum(map(budget.measure, messages))
    if required <= budget.input_limit:
        return messages
    projected = list(messages)
    for index, message in enumerate(messages):
        if not isinstance(message, ToolResult):
            continue
        room = budget.cost(message.text) - (required - budget.input_limit)
        fitted = budget.fit_result(message, room)
        projected[index] = fitted
        required -= budget.measure(message) - budget.measure(fitted)
        if required <= budget.input_limit:
            return tuple(projected)
    raise ContextOverflow(required, budget.input_limit)


def _suffix(costs: list[int], room: int) -> int:
    """Index of the oldest complete turn in the longest contiguous recent suffix."""
    start = len(costs)
    while start and costs[start - 1] <= room:
        start -= 1
        room -= costs[start]
    return start


@dataclass(frozen=True, slots=True)
class ContextBuilder:
    """Immutable configuration; build() keeps all work local to a single model call."""

    budget: ContextBudget | None = None
    system: tuple[SystemMessage, ...] = ()
    summarize: Summarizer | None = None

    def __post_init__(self) -> None:
        if self.budget is not None and not isinstance(self.budget, ContextBudget):
            raise TypeError("budget must be a ContextBudget")
        object.__setattr__(self, "system", tuple(self.system))
        if any(not isinstance(item, SystemMessage) for item in self.system):
            raise TypeError("system must contain only SystemMessage values")
        if self.summarize is not None and not callable(self.summarize):
            raise TypeError("summarize must be callable")

    async def build(
        self, context: ModelContext, *, hooks: tuple[BeforeModel, ...] = (),
    ) -> ContextPlan:
        """Resolve plugin contributions against the original read-only view, in order."""
        system = list(self.system)
        notes: list[ContextNote] = []
        task = asyncio.current_task()
        for hook in hooks:
            addition = hook(context)
            if inspect.isawaitable(addition):
                addition = await addition
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
            if isinstance(addition, SystemMessage):
                system.append(addition)
            elif isinstance(addition, ContextNote):
                notes.append(addition)
            elif addition is not None:
                raise TypeError("before_model must return SystemMessage, ContextNote or None")

        notes.sort(key=lambda item: -item.priority)
        if self.budget is None:
            messages = (*system, *notes, *context.messages) if system or notes else context.messages
            return ContextPlan(messages, context.tools, None)
        return await self._plan(context, self.budget, system, notes)

    async def _plan(
        self, context: ModelContext, budget: ContextBudget,
        system: list[SystemMessage], notes: list[ContextNote],
    ) -> ContextPlan:
        tools_cost = sum(map(budget.measure, context.tools))
        fixed = tools_cost + sum(map(budget.measure, system))
        groups = _turns(budget.cap_results(context.messages))
        current = _fit_current(groups.pop(), budget, fixed)
        room = budget.input_limit - fixed - sum(map(budget.measure, current))

        costs = [sum(map(budget.measure, group)) for group in groups]
        # Protect the most recent completed exchange when it fits. Optional notes
        # compete by priority for the remaining space, never for the current turn.
        newest = costs[-1] if costs and costs[-1] <= room else 0
        selected = []
        for note in notes:
            cost = budget.measure(note)
            if cost <= room - newest:
                selected.append(note)
                room -= cost

        start = _suffix(costs, room)
        summary: tuple[ContextNote, ...] = ()
        failed = False
        if start and self.summarize is not None and budget.max_summary_tokens:
            # If compression fails or opts out, use the maximal uncompressed suffix.
            reserve = min(budget.max_summary_tokens, room - newest)
            cut = _suffix(costs, room - reserve)
            summary, failed = await summarize_prefix(self.summarize, groups[:cut], reserve, budget)
            if summary:
                start = cut

        retained = tuple(m for group in groups[start:] for m in group) + current
        messages: tuple[Message, ...] = (*system, *summary, *selected, *retained)
        used = tools_cost + sum(map(budget.measure, messages))
        if used > budget.input_limit:
            raise ContextOverflow(used, budget.input_limit)
        originals = context.messages[-len(retained):]
        report = ContextPrepared(
            run_id=context.run_id, step=context.step, input_limit=budget.input_limit,
            input_tokens=used, tool_schema_tokens=tools_cost, kept_turns=len(groups) - start,
            dropped_turns=start, dropped_notes=len(notes) - len(selected),
            truncated_results=sum(
                isinstance(new, ToolResult) and new != old
                for new, old in zip(retained, originals, strict=True)
            ),
            summary_tokens=sum(map(budget.measure, summary)), summary_failed=failed,
        )
        return ContextPlan(messages, context.tools, report)

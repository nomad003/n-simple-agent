"""The sole execution path for a tool proposed by a model."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

from ..contracts import ModelProtocolError, ToolCall, ToolResult
from ..events import MessageAdded, ToolApprovalRequested
from .permissions import ToolApprover, ToolPolicy, needs_approval, require_approval
from .registry import ToolRegistry


class ToolExecutor:
    """Pin the inventory and policy for one run; never reuse a call id."""

    def __init__(
        self,
        registry: ToolRegistry,
        policies: tuple[ToolPolicy, ...],
        approve: ToolApprover | None,
    ) -> None:
        self._registry = registry
        self._policies = policies
        self._approve = approve
        self._seen: set[str] = set()
        self.specs = registry.specs

    async def invoke(
        self, run_id: str, call: ToolCall
    ) -> AsyncGenerator[MessageAdded | ToolApprovalRequested, None]:
        if call.call_id in self._seen:
            raise ValueError(f"duplicate tool call id: {call.call_id}")
        tool = self._registry.resolve(call.name)
        try:
            tool.spec.validate(call.arguments)
        except ValueError as exc:
            raise ModelProtocolError(str(exc)) from exc
        self._seen.add(call.call_id)
        yield MessageAdded(run_id, call)

        if await needs_approval(call, tool.permission, self._policies):
            request = ToolApprovalRequested(run_id, call)
            yield request
            await require_approval(request, self._approve)

        # A host callback may have swallowed cancellation while awaiting approval.
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        argument = call.argument if tool.spec.parameters is None else call.arguments
        output = await tool.execute(argument)
        if not isinstance(output, str):
            raise TypeError("tool result must be text")
        yield MessageAdded(run_id, ToolResult(call.call_id, output))

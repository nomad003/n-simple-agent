"""The sole execution path for a tool proposed by a model."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterable
from typing import Protocol

from ..contracts import ModelProtocolError, ToolCall, ToolResult, ToolSpec
from ..events import MessageAdded, ToolApprovalRequested
from .permissions import (
    ToolApprovalRequired,
    ToolApprover,
    ToolPolicy,
    needs_approval,
    require_approval,
)
from .registry import ToolRegistry


class ToolCheckpoints(Protocol):
    """Execution barriers, not observers. Failure must stop the effect."""

    @property
    def waiting(self) -> bool: ...

    async def request(self, call: ToolCall, spec: ToolSpec, version: str) -> None: ...

    async def claim(self, call: ToolCall) -> None: ...


class ApprovalPaused(Exception):
    """A saved proposal awaits a later invocation; no tool has been claimed."""


class ToolExecutor:
    """Pin the inventory and policy for one run; never reuse a call id."""

    def __init__(
        self,
        registry: ToolRegistry,
        policies: tuple[ToolPolicy, ...],
        approve: ToolApprover | None,
        checkpoints: ToolCheckpoints,
        prior_calls: Iterable[str] = (),
    ) -> None:
        self._registry = registry
        self._policies = policies
        self._approve = approve
        self._checkpoints = checkpoints
        self._seen = set(prior_calls)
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
        if not self._checkpoints.waiting:
            yield MessageAdded(run_id, call)

        # Always re-evaluate today's policies, even for yesterday's proposal.
        required = await needs_approval(call, tool.permission, self._policies)
        if required or self._checkpoints.waiting:
            await self._checkpoints.request(call, tool.spec, tool.version)
            request = ToolApprovalRequested(run_id, call)
            yield request
            try:
                await require_approval(request, self._approve)
            except ToolApprovalRequired as exc:
                # A host may have a decision only for a previous call in this run.
                if not self._checkpoints.waiting:
                    raise
                raise ApprovalPaused from exc

        # A host callback may have swallowed cancellation while awaiting approval.
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        await self._checkpoints.claim(call)
        argument = call.argument if tool.spec.parameters is None else call.arguments
        output = await tool.execute(argument)
        if not isinstance(output, str):
            raise TypeError("tool result must be text")
        yield MessageAdded(run_id, ToolResult(call.call_id, output))

"""Policies only tighten access. Only the host can approve a specific request."""
from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from enum import Enum
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from ..contracts import ToolCall
    from ..events import ToolApprovalRequested


class ToolPermission(Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


ToolPolicy: TypeAlias = Callable[["ToolCall"], ToolPermission | Awaitable[ToolPermission]]
ToolApprover: TypeAlias = Callable[["ToolApprovalRequested"], bool | Awaitable[bool]]


class ToolDenied(PermissionError):
    """A policy or the host rejected the call."""


class ToolApprovalRequired(PermissionError):
    """No decision yet. A host approver can raise this to defer a persisted call."""


async def needs_approval(
    call: ToolCall, permission: ToolPermission, policies: tuple[ToolPolicy, ...]
) -> bool:
    if permission is ToolPermission.DENY:
        raise ToolDenied(f"tool denied: {call.name}")
    required = permission is ToolPermission.REQUIRE_APPROVAL
    for policy in policies:
        decision = policy(call)
        if inspect.isawaitable(decision):
            decision = await decision
        if not isinstance(decision, ToolPermission):
            raise TypeError("tool policy must return a ToolPermission")
        if decision is ToolPermission.DENY:
            raise ToolDenied(f"tool denied: {call.name}")
        required = required or decision is ToolPermission.REQUIRE_APPROVAL
    return required


async def require_approval(request: ToolApprovalRequested, approve: ToolApprover | None) -> None:
    if approve is None:
        raise ToolApprovalRequired(f"approval required: {request.call.name}")
    decision = approve(request)
    if inspect.isawaitable(decision):
        decision = await decision
    if decision is not True:
        raise ToolDenied(f"approval denied: {request.call.name}")

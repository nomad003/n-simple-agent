"""Explicit, transport-independent projection. Never serialize a raw event or exception."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from agent_runtime import (
    ChatEvent,
    ChatResponse,
    ChatSessionNotFound,
    ChatStarted,
    ContextOverflow,
    ContextPrepared,
    ModelProtocolError,
    PendingApproval,
    Reply,
    Session,
    SessionConflict,
    StepLimitExceeded,
    TextDelta,
    ToolDenied,
    UserMessage,
)


def pending_data(pending: PendingApproval) -> dict[str, Any]:
    # Only the authenticated owner should receive these values for review.
    call = pending.call
    return {"run_id": pending.run_id, "call_id": call.call_id,
            "name": call.name, "arguments": call.arguments_dict()}


def session_data(session: Session) -> dict[str, Any]:
    return {
        "session_id": session.session_id,
        "branch": session.branch,
        "messages": [
            {"role": "user" if isinstance(m, UserMessage) else "assistant", "text": m.text}
            for m in session.history if isinstance(m, (UserMessage, Reply))
        ],
        "pending": pending_data(session.pending) if session.pending else None,
    }


def response_data(response: ChatResponse) -> dict[str, Any]:
    return {
        "request_id": response.request_id, "session_id": response.session_id,
        "run_id": response.run_id, "status": response.status, "reply": response.reply,
        "pending": pending_data(response.pending) if response.pending else None,
    }


def event_data(event: ChatEvent) -> tuple[str, dict[str, Any]]:
    if isinstance(event, ChatStarted):
        return "started", asdict(event)
    if isinstance(event, ContextPrepared):
        return "context", asdict(event)
    if isinstance(event, TextDelta):
        return "delta", asdict(event)
    if isinstance(event, ChatResponse):
        return "done", response_data(event)
    # A proposal is not a terminal pause. Publish review details only on `done`.
    return "approval", {"run_id": event.run_id, "call_id": event.call.call_id}


def error_code(exc: Exception) -> tuple[int, str]:
    if isinstance(exc, ChatSessionNotFound):
        return 404, "session_not_found"
    if isinstance(exc, SessionConflict):
        return 409, "session_conflict"
    if isinstance(exc, ToolDenied):
        return 403, "tool_denied"
    if isinstance(exc, ContextOverflow):
        return 413, "context_overflow"
    if isinstance(exc, StepLimitExceeded):
        return 422, "step_limit"
    if isinstance(exc, TimeoutError):
        return 504, "timeout"
    if isinstance(exc, (ModelProtocolError, ConnectionError)):
        return 502, "model_unavailable"
    if type(exc).__module__.split(".")[0] in {"httpx", "httpx_sse"}:
        # Optional dependency: importing this file must work for the stdlib-only CLI.
        import httpx

        if isinstance(exc, httpx.TimeoutException):
            return 504, "timeout"
        if isinstance(exc, httpx.HTTPError):
            return 502, "model_unavailable"
    return 500, "execution_failed"

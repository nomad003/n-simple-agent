"""A chat request selects a session and plugins, then projects one Agent stream."""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncGenerator, Iterable
from contextlib import aclosing
from uuid import uuid4

from ..contracts import Reply
from ..events import (
    ContextPrepared,
    MessageAdded,
    RunEnded,
    RunStarted,
    TextDelta,
    ToolApprovalRequested,
)
from ..plugins import Plugin
from ..runtime import AgentRuntime
from ..session import PendingApproval, SessionConflict
from .contracts import (
    ChatContext,
    ChatEvent,
    ChatPluginFactory,
    ChatRequest,
    ChatResponse,
    ChatResume,
    ChatStarted,
)
from .sessions import ChatSessions


def _select(pending: PendingApproval | None, request: ChatResume) -> PendingApproval:
    if (
        pending is None
        or pending.run_id != request.run_id
        or pending.call.call_id != request.call_id
    ):
        raise SessionConflict("stale or mismatched approval")
    return pending


class ChatRuntime:
    """Borrow the host's AgentRuntime. The host owns authentication and Agent lifetime."""

    def __init__(
        self,
        agent: AgentRuntime,
        *,
        sessions: ChatSessions | None = None,
        request_plugins: ChatPluginFactory | None = None,
    ) -> None:
        if request_plugins is not None and not callable(request_plugins):
            raise TypeError("request_plugins must be callable")
        self._agent = agent
        self.sessions = sessions if sessions is not None else ChatSessions()
        self._request_plugins = request_plugins

    async def run(
        self, request: ChatRequest | ChatResume, *, user_id: str, plugins: Iterable[Plugin] = (),
    ) -> ChatResponse:
        """Collect the terminal projection; never assemble an answer from previews."""
        async with aclosing(self.stream(request, user_id=user_id, plugins=plugins)) as events:
            async for event in events:
                if isinstance(event, ChatResponse):
                    return event
        raise RuntimeError("chat stream ended without a response")

    async def stream(
        self, request: ChatRequest | ChatResume, *, user_id: str, plugins: Iterable[Plugin] = (),
    ) -> AsyncGenerator[ChatEvent, None]:
        """Project previews and committed outcomes. Close early exits with aclosing()."""
        if not isinstance(request, (ChatRequest, ChatResume)):
            raise TypeError("expected ChatRequest or ChatResume")
        request_id = uuid4().hex
        async with self.sessions.open(user_id, request.session_id) as session:
            if isinstance(request, ChatResume):
                prompt: str | PendingApproval = _select(session.pending, request)
            else:
                if session.pending is not None:
                    raise SessionConflict("resume or reject the pending approval first")
                prompt = request.prompt
            context = ChatContext(request_id, user_id, session.session_id, session.branch, request)
            extra = await self._plugins(context, plugins)
            reply = None
            end = None
            source = self._agent.stream(prompt, session=session, plugins=extra)
            async with aclosing(source):
                async for event in source:
                    if isinstance(event, RunStarted):
                        yield ChatStarted(request_id, session.session_id, event.run_id)
                    elif isinstance(event, (TextDelta, ContextPrepared, ToolApprovalRequested)):
                        yield event
                    elif isinstance(event, MessageAdded) and isinstance(event.message, Reply):
                        reply = event.message.text
                    elif isinstance(event, RunEnded):
                        # Drain: Agent re-raises the original exception after a failed end.
                        end = event
            if end is None or end.status not in ("completed", "waiting_approval"):
                raise RuntimeError("agent ended without a chat result")
            pending = session.pending if end.status == "waiting_approval" else None
            response = ChatResponse(request_id, session.session_id, end.run_id, reply, pending)
        # Hand off only after plugin cleanup, run lease and any file lock are released.
        yield response

    async def reject(self, request: ChatResume, *, user_id: str) -> None:
        """Resolve an owned pending proposal without entering the Agent."""
        if not isinstance(request, ChatResume):
            raise TypeError("expected ChatResume")
        async with self.sessions.open(user_id, request.session_id) as session:
            await session.reject(_select(session.pending, request))

    async def _plugins(self, context: ChatContext, plugins: Iterable[Plugin]) -> tuple[Plugin, ...]:
        if self._request_plugins is None:
            return tuple(plugins)
        bound = self._request_plugins(context)
        if inspect.isawaitable(bound):
            bound = await bound
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        return (*bound, *plugins)

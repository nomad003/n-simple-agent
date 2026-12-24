"""Single composition root for the local terminal and authenticated HTTP hosts."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from agent_runtime import (
    AgentRuntime,
    ChatContext,
    ChatEvent,
    ChatPluginFactory,
    ChatRequest,
    ChatResponse,
    ChatResume,
    ChatRuntime,
    ChatSessions,
    ContextBudget,
    ContextBuilder,
    Message,
    Model,
    ModelOutput,
    Plugin,
    Reply,
    StreamingModel,
    TextChunk,
    ToolApprovalRequested,
    ToolApprovalRequired,
    ToolResult,
    ToolSpec,
    UserMessage,
    extractive_summary,
)
from plugins.telemetry import JsonlTelemetry

from .settings import Settings


class EchoModel:
    """Network-free smoke model, not a tool-call or command parser."""

    async def stream(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...],
    ) -> AsyncIterator[ModelOutput]:
        last = messages[-1]
        if isinstance(last, ToolResult):
            # An offline host may resume a saved proposal. Never echo its raw result.
            yield Reply("[echo] tool completed")
            return
        if not isinstance(last, UserMessage):
            raise TypeError("missing echo input")
        yield TextChunk("[echo] ")
        yield TextChunk(last.text)
        yield Reply("[echo] " + last.text)


class ChatTimeout(TimeoutError):
    """A host deadline, distinct from a timeout raised by a provider or tool."""

    def __init__(self, seconds: float, *, total: bool) -> None:
        self.seconds = seconds
        self.total = total
        super().__init__("turn deadline exceeded" if total else "chat stream stalled")


class _TimedChat(ChatRuntime):
    """Apply host limits to pulls only. Inherited run() and approvals consume this same stream."""

    def __init__(self, agent: AgentRuntime, settings: Settings, plugins: ChatPluginFactory) -> None:
        sessions = ChatSessions(settings.session_dir, context_turns=settings.context_turns)
        super().__init__(agent, sessions=sessions, request_plugins=plugins)
        self._idle = settings.timeout
        self._total = settings.turn_timeout

    async def stream(
        self, request: ChatRequest | ChatResume, *, user_id: str, plugins: Iterable[Plugin] = (),
    ) -> AsyncGenerator[ChatEvent, None]:
        loop = asyncio.get_running_loop()
        started = loop.time()
        source = super().stream(request, user_id=user_id, plugins=plugins)
        async with aclosing(source):
            while True:
                now = loop.time()
                deadline = now + self._idle
                limit = self._idle
                total = False
                if self._total is not None and started + self._total <= deadline:
                    total = True
                    limit = self._total
                    deadline = started + limit
                    if deadline <= now:
                        raise ChatTimeout(limit, total=True)
                timer = asyncio.timeout_at(deadline)
                try:
                    async with timer:
                        event = await anext(source, None)
                except TimeoutError as exc:
                    if not timer.expired():
                        raise  # Preserve a provider's or tool's own TimeoutError.
                    raise ChatTimeout(limit, total=total) from exc
                if event is None:
                    return
                # No timer may cancel a consumer while it processes an event. A committed
                # response is final even if the consumer takes a long time to read EOF.
                yield event
                if isinstance(event, ChatResponse):
                    return


@dataclass(frozen=True, slots=True)
class Host:
    chat: ChatRuntime
    telemetry: JsonlTelemetry | None
    timeout: float
    _grant: ContextVar[ChatResume | None] = field(repr=False)
    tool_specs: Callable[[str], tuple[ToolSpec, ...]] = field(repr=False)

    async def approve(self, user_id: str, selector: ChatResume) -> ChatResponse:
        """An explicit host decision for one owned proposal, not a run-wide grant."""
        if not isinstance(selector, ChatResume):
            raise TypeError("approval requires a chat selector")
        token = self._grant.set(selector)
        try:
            return await self.chat.run(selector, user_id=user_id)
        finally:
            self._grant.reset(token)


@asynccontextmanager
async def open_host(
    settings: Settings, *, model: Model | StreamingModel | None = None,
    plugins: Iterable[Plugin] = (),
) -> AsyncIterator[Host]:
    """Share resources for the host lifetime, never a user's authority across requests."""
    async with AsyncExitStack() as stack:
        if model is None and settings.model:
            try:
                import httpx

                from agent_runtime.providers.openai import OpenAIChatModel
            except ModuleNotFoundError as exc:
                raise RuntimeError("install the openai extra to use LLM_MODEL") from exc
            client = await stack.enter_async_context(httpx.AsyncClient(
                base_url=settings.api_base,
                headers={"Authorization": f"Bearer {settings.api_key}"},
                timeout=settings.timeout,
            ))
            model = OpenAIChatModel(client, settings.model)
        if model is None:
            model = EchoModel()

        shared = list(plugins)
        if settings.skills_dir is not None:
            from plugins.skills import SkillCatalog, skills_plugin

            catalog = await asyncio.to_thread(SkillCatalog, settings.skills_dir)
            shared.append(skills_plugin(catalog))
        memory = None
        if settings.memory_db is not None:
            from plugins.memory import MemoryStore, memory_plugin

            memory = await asyncio.to_thread(MemoryStore, settings.memory_db)
        trace = None
        if settings.trace_file is not None:
            trace = await stack.enter_async_context(JsonlTelemetry(settings.trace_file))

        def user_plugins(user_id: str) -> list[Plugin]:
            if memory is None:
                return []
            return [memory_plugin(memory, user_id=user_id, allow_writes=settings.memory_writes)]

        def for_request(ctx: ChatContext) -> list[Plugin]:
            local = user_plugins(ctx.user_id)
            if trace is not None:
                local.insert(0, trace.plugin(ctx))
            return local

        grant: ContextVar[ChatResume | None] = ContextVar("approval", default=None)

        def confirm(request: ToolApprovalRequested) -> bool:
            # Chat already checked the owner, session and selector against the log.
            selected = grant.get()
            if (
                selected is None or selected.run_id != request.run_id
                or selected.call_id != request.call.call_id
            ):
                raise ToolApprovalRequired("a separate decision is required")
            grant.set(None)
            return True

        context = ContextBuilder(
            ContextBudget(settings.max_input_tokens),
            summarize=extractive_summary,
        )
        agent = await stack.enter_async_context(AgentRuntime(
            model, plugins=shared, max_steps=settings.max_steps,
            context=context, approve_tool=confirm,
        ))

        def tool_specs(user_id: str) -> tuple[ToolSpec, ...]:
            # Use the runtime's inventory, not a second hard-coded list of tool names.
            if settings.max_steps == 1:
                return ()
            return agent.tool_specs(plugins=user_plugins(user_id))

        chat = _TimedChat(agent, settings, for_request)
        yield Host(chat, trace, settings.timeout, grant, tool_specs)

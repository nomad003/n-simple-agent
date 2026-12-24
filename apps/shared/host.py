"""Single composition root for the local terminal and authenticated HTTP hosts."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from agent_runtime import (
    AgentRuntime,
    ChatContext,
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

        sessions = ChatSessions(settings.session_dir, context_turns=settings.context_turns)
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

        chat = ChatRuntime(agent, sessions=sessions, request_plugins=for_request)
        yield Host(chat, trace, settings.timeout, grant, tool_specs)

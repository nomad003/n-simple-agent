"""Next adapter: the public Agent stream and the same Host used by CLI / HTTP."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path

from agent_runtime import (
    AgentRuntime,
    ChatRequest,
    ChatResponse,
    ChatResume,
    ChatSessionNotFound,
    Message,
    MessageAdded,
    ModelOutput,
    Plugin,
    Reply,
    RunEnded,
    SessionConflict,
    SessionCorrupt,
    TextChunk,
    TextDelta,
    Tool,
    ToolArguments,
    ToolCall,
    ToolPermission,
    ToolResult,
    ToolSpec,
    UserMessage,
)

from .workload import (
    DESCRIPTION,
    INPUT_LIMIT,
    OWNER,
    SCHEMA,
    STEPS,
    TOOL,
    Answer,
    Conversation,
    CorruptedLog,
    Run,
    Sample,
    Script,
)


class Model:
    def __init__(self, script: Script) -> None:
        self.script = script

    async def stream(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...],
    ) -> AsyncIterator[ModelOutput]:
        visible = tuple(m.text for m in messages if isinstance(m, (UserMessage, Reply, ToolResult)))
        result = isinstance(messages[-1], ToolResult)
        if result and self.script.mode == "tool":
            call, output = messages[-2:]
            if (
                not isinstance(call, ToolCall) or not isinstance(output, ToolResult)
                or call.call_id != output.call_id
            ):
                raise RuntimeError("unpaired tool result")
        parts = self.script.model(visible, tool_result=result)
        async with aclosing(parts):
            async for kind, text in parts:
                if kind == "call":
                    if [tool.name for tool in tools] != [TOOL]:
                        raise RuntimeError("missing or unexpected tool")
                    yield ToolCall("c1", TOOL, arguments={"text": text})
                elif kind == "delta":
                    yield TextChunk(text)
                else:
                    yield Reply(text)


def _plugins(script: Script) -> tuple[Plugin, ...]:
    if script.mode == "observer":
        return (Plugin("broken", on_event=script.observe),)
    if not script.use_tool:
        return ()

    async def execute(args: ToolArguments) -> str:
        return json.dumps({"output": script.execute(args["text"])})

    permission = (
        ToolPermission.REQUIRE_APPROVAL if script.mode == "approval" else ToolPermission.ALLOW
    )
    tool = Tool(ToolSpec(TOOL, DESCRIPTION, SCHEMA), execute, permission)
    return (Plugin("tools", (tool,)),)


@asynccontextmanager
async def agent(script: Script) -> AsyncIterator[Run]:
    async with AgentRuntime(Model(script), plugins=_plugins(script), max_steps=STEPS) as runtime:
        async def run(row: Sample) -> None:
            async with aclosing(runtime.stream(row.prompt)) as events:
                async for event in events:
                    if row.events is not None:
                        row.events.append(
                            type(event.message).__name__ if isinstance(event, MessageAdded)
                            else type(event).__name__
                        )
                    if isinstance(event, TextDelta):
                        row.delta(event.text)
                        if row.stop_at_delta:
                            break
                    elif isinstance(event, MessageAdded) and isinstance(event.message, Reply):
                        row.reply = event.message.text
                    elif isinstance(event, RunEnded):
                        row.status = event.status

        yield run


def _answer(result: ChatResponse) -> Answer:
    proposal = result.resume_request() if result.pending is not None else None
    return Answer(result.session_id, result.status, result.reply, proposal)


@asynccontextmanager
async def chat(script: Script, root: Path) -> AsyncIterator[Conversation]:
    from apps.shared import Settings, open_host

    settings = Settings(
        session_dir=root, max_steps=STEPS, max_input_tokens=INPUT_LIMIT,
        context_turns=None if script.mode == "budget" else 1,
    )
    async with open_host(settings, model=Model(script), plugins=_plugins(script)) as host:
        async def ask(text: str, sid: str) -> Answer:
            return _answer(await host.chat.run(ChatRequest(text, sid or None), user_id=OWNER))

        async def history(sid: str, owner: str) -> tuple[str, ...] | None:
            try:
                async with host.chat.sessions.open(owner, sid) as session:
                    return tuple(
                        m.text for m in session.history if isinstance(m, (UserMessage, Reply))
                    )
            except ChatSessionNotFound:
                return None
            except SessionCorrupt as exc:
                raise CorruptedLog(type(exc).__name__) from exc

        async def decide(paused: Answer, approve: bool) -> Answer:
            if not isinstance(paused.proposal, ChatResume):
                raise TypeError("no approval proposal")
            try:
                if approve:
                    return _answer(await host.approve(OWNER, paused.proposal))
                await host.chat.reject(paused.proposal, user_id=OWNER)
                return Answer(paused.session_id, "rejected", None)
            except SessionConflict:
                return Answer(paused.session_id, "conflict", None)

        yield Conversation(ask, history, decide)

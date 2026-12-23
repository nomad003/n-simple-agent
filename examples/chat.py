"""Offline host: stream a first answer, reopen the chat and continue via run()."""
import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_runtime import (
    AgentRuntime,
    ChatContext,
    ChatRequest,
    ChatResponse,
    ChatRuntime,
    ChatSessions,
    ContextNote,
    Message,
    ModelOutput,
    Plugin,
    Reply,
    TextChunk,
    TextDelta,
    ToolSpec,
    UserMessage,
)


class DemoModel:
    async def stream(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]
    ) -> AsyncIterator[ModelOutput]:
        questions = [m.text for m in messages if isinstance(m, UserMessage)]
        project = next(m.text for m in messages if isinstance(m, ContextNote))
        parts = (project, f"，这是第 {len(questions)} 轮。", f"第一条消息是：{questions[0]}")
        for part in parts:
            yield TextChunk(part)
        yield Reply("".join(parts))


def plugins_for(ctx: ChatContext) -> tuple[Plugin, ...]:
    # Look up trusted account data by authenticated identity, never by client metadata.
    project = {"alice": "云雀", "bob": "青松"}[ctx.user_id]
    return (Plugin("project", before_model=lambda _: ContextNote(f"项目：{project}")),)


async def demo(directory: Path) -> None:
    async with AgentRuntime(DemoModel()) as agent:
        chat = ChatRuntime(agent, sessions=ChatSessions(directory), request_plugins=plugins_for)
        first = ChatRequest("今天评审设计。")
        async for event in chat.stream(first, user_id="alice"):
            if isinstance(event, TextDelta):
                print(event.text, end="", flush=True)
            elif isinstance(event, ChatResponse):
                session_id = event.session_id
                print()

        reopened = ChatRuntime(agent, sessions=ChatSessions(directory), request_plugins=plugins_for)
        follow_up = ChatRequest("还记得第一条消息吗？", session_id=session_id)
        print((await reopened.run(follow_up, user_id="alice")).reply)
        print((await reopened.run(ChatRequest("独立的会话。"), user_id="bob")).reply)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(demo(Path(directory)))

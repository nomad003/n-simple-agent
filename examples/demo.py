"""Offline host: a streaming model, a tool plugin and a read-only observer."""
import asyncio
from collections.abc import AsyncIterator

from agent_runtime import (
    AgentRuntime,
    Event,
    Message,
    MessageAdded,
    ModelOutput,
    Plugin,
    Reply,
    RunEnded,
    RunStarted,
    TextChunk,
    TextDelta,
    Tool,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)


class DemoModel:
    async def stream(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]
    ) -> AsyncIterator[ModelOutput]:
        last = messages[-1]
        if isinstance(last, UserMessage) and any(t.name == "length" for t in tools):
            yield ToolCall("call-1", "length", last.text)
            return
        parts = (
            ("字符数：", last.text) if isinstance(last, ToolResult) else ("没有可用的计数工具。",)
        )
        for text in parts:
            yield TextChunk(text)
        yield Reply("".join(parts))


async def length(text: str) -> str:
    return str(len(text))


def show(event: Event) -> None:
    if isinstance(event, RunStarted):
        print(f"run: {event.run_id}")
    elif isinstance(event, MessageAdded) and not isinstance(event.message, Reply):
        print(f"  {event.message!r}")
    elif isinstance(event, RunEnded):
        print(f"end: {event.status}")


async def main() -> None:
    counter = Plugin("counter", tools=(Tool(ToolSpec("length", "统计字符数"), length),))
    runtime = AgentRuntime(DemoModel(), plugins=[Plugin("console", on_event=show)])
    async for event in runtime.stream("你好，世界！", plugins=[counter]):
        if isinstance(event, TextDelta):
            print(event.text, end="", flush=True)
        elif isinstance(event, MessageAdded) and isinstance(event.message, Reply):
            print()  # The delta renderer already displayed this model's full answer.


if __name__ == "__main__":
    asyncio.run(main())

"""Offline host: one model adapter, one tool plugin, one independent observer."""
import asyncio

from agent_runtime import (
    AgentRuntime, Event, Message, MessageAdded, Plugin, Reply, RunEnded, Tool,
    ToolCall, ToolResult, ToolSpec, UserMessage,
)


class DemoModel:
    async def complete(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]
    ) -> Reply | ToolCall:
        last = messages[-1]
        if isinstance(last, ToolResult):
            return Reply(f"字符数：{last.text}")
        if isinstance(last, UserMessage) and any(t.name == "length" for t in tools):
            return ToolCall("call-1", "length", last.text)
        return Reply("没有可用的计数工具。")


async def length(text: str) -> str:
    return str(len(text))


def show(event: Event) -> None:
    if isinstance(event, MessageAdded):
        print(f"  {event.message!r}")
    elif isinstance(event, RunEnded):
        print(f"end: {event.status}")
    else:
        print(f"run: {event.run_id}")


async def main() -> None:
    counter = Plugin("counter", tools=(Tool(ToolSpec("length", "统计字符数"), length),))
    runtime = AgentRuntime(DemoModel(), plugins=[Plugin("console", on_event=show)])
    reply = await runtime.run("你好，世界！", plugins=[counter])
    print(reply.text)


if __name__ == "__main__":
    asyncio.run(main())

"""Offline: fork a conversation, reopen its log and decide one pending note."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_runtime import (
    AgentRuntime,
    Message,
    PendingApproval,
    Plugin,
    Reply,
    Session,
    Tool,
    ToolCall,
    ToolDenied,
    ToolPermission,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from examples.approval import confirm


class LocalModel:
    async def complete(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]
    ) -> Reply | ToolCall:
        last = messages[-1]
        if isinstance(last, ToolResult):
            return Reply(last.text)
        if isinstance(last, UserMessage) and last.text == "记录周会":
            return ToolCall("note-1", "note", "周会")
        return Reply("已了解。")


async def demo(path: Path) -> None:
    notes = []

    async def note(text: str) -> str:
        notes.append(text)
        return "已记录。"

    tool = Tool(ToolSpec("note", "添加内存笔记"), note, ToolPermission.REQUIRE_APPROVAL)
    plugin = Plugin("notes", (tool,))
    async with Session.open(path) as session, AgentRuntime(LocalModel(), plugins=[plugin]) as agent:
        await agent.run("今天有周会", session=session)
        await session.fork("notes")
        result = await agent.run("记录周会", session=session)
        if isinstance(result, PendingApproval):
            print("关闭会话，待确认：", result.call.arguments_dict())

    async with (
        Session.open(path) as restored,
        AgentRuntime(LocalModel(), plugins=[plugin], approve_tool=confirm) as agent,
    ):
        print("恢复分支：", restored.branch, "；尚未执行：", notes)
        if restored.pending is not None:
            try:
                await agent.run(restored.pending, session=restored)
            except ToolDenied:
                print("已拒绝。")
        print("notes 分支：", restored.history)
        await restored.checkout("main")
        print("main 分支：", restored.history)
        print("当前笔记：", notes)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(demo(Path(directory) / "session.jsonl"))

"""Offline: let a scripted model request a skill and use a matching saved preference."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_runtime import (
    AgentRuntime,
    ChatContext,
    ChatRequest,
    ChatRuntime,
    ContextNote,
    Message,
    Plugin,
    Reply,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from plugins.memory import MemoryStore, memory_plugin
from plugins.skills import SkillCatalog, skills_plugin


class DemoModel:
    async def complete(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...],
    ) -> Reply | ToolCall:
        notes = [m.text for m in messages if isinstance(m, ContextNote)]
        last = messages[-1]
        if isinstance(last, UserMessage):
            if "周报" in last.text and any("status-report" in note for note in notes):
                print("  根据目录请求 status-report，尚未读取正文。")
                return ToolCall("read-1", "load_skill", arguments={"name": "status-report"})
            return Reply("这次不需要技能。")
        if isinstance(last, ToolResult) and "待确认" in last.text:
            facts = next(
                (n.removeprefix("Saved facts: ") for n in notes if n.startswith("Saved facts: ")),
                "{}",
            )
            project = json.loads(facts).get("周报项目", "未指定项目")
            return Reply(f"{project}｜已完成：接口联调；下一步：暂无；待确认：暂无。")
        return Reply("没有可用的报告模板。")


async def demo(path: Path) -> None:
    # Explicit host write. No conversation is ingested automatically.
    await MemoryStore(path).remember("alice", "周报项目", "云雀")
    store = MemoryStore(path)
    skills = skills_plugin(SkillCatalog(Path(__file__).with_name("skills")))

    def plugins_for(ctx: ChatContext) -> tuple[Plugin, ...]:
        return (memory_plugin(store, user_id=ctx.user_id),)

    async with AgentRuntime(DemoModel(), plugins=[skills]) as agent:
        chat = ChatRuntime(agent, request_plugins=plugins_for)
        # No session_id: each call opens a new conversation.
        for user, question in (
            ("alice", "你好"),
            ("alice", "写周报：接口联调已完成"),
            ("bob", "写周报：接口联调已完成"),
        ):
            result = await chat.run(ChatRequest(question), user_id=user)
            print(f"{user}: {result.reply}")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(demo(Path(directory) / "memory.sqlite3"))

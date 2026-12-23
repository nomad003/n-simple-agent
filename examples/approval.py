"""Offline: explicitly approve one change to an in-memory list, or decline it."""
import asyncio
import json

from agent_runtime import (
    AgentRuntime,
    Message,
    Plugin,
    Reply,
    Tool,
    ToolApprovalRequested,
    ToolArguments,
    ToolCall,
    ToolDenied,
    ToolPermission,
    ToolResult,
    ToolSpec,
)


class DemoModel:
    async def complete(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]
    ) -> Reply | ToolCall:
        last = messages[-1]
        if isinstance(last, ToolResult):
            return Reply(last.text)
        return ToolCall("call-1", "add_note", arguments={"title": "周会", "priority": 2})


async def confirm(request: ToolApprovalRequested) -> bool:
    call = request.call
    args = json.dumps(call.arguments_dict(), ensure_ascii=False)
    try:
        answer = await asyncio.to_thread(input, f"允许执行 {call.name} {args}？[y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() == "y"


async def main() -> None:
    notes: list[str] = []

    async def add_note(args: ToolArguments) -> str:
        notes.append(f"P{args['priority']} {args['title']}")
        return "已添加。"

    spec = ToolSpec("add_note", "添加一条内存笔记", parameters={
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 1},
            "priority": {"type": "integer", "minimum": 1, "maximum": 3},
        },
        "required": ["title", "priority"],
    })
    tool = Tool(spec, add_note, permission=ToolPermission.REQUIRE_APPROVAL)
    runtime = AgentRuntime(DemoModel(), plugins=[Plugin("notes", (tool,))], approve_tool=confirm)
    try:
        reply = await runtime.run("添加周会笔记，优先级 2")
        print(reply.text)
    except ToolDenied:
        print("已拒绝。")
    print("当前笔记：", notes)


if __name__ == "__main__":
    asyncio.run(main())

"""Offline: compare the actual model input against an intact session history."""
import asyncio

from agent_runtime import (
    AgentRuntime,
    ContextBudget,
    ContextBuilder,
    ContextNote,
    ContextPrepared,
    Message,
    Plugin,
    PluginContext,
    Reply,
    Session,
    SystemMessage,
    ToolCall,
    ToolSpec,
    extractive_summary,
)


class PreviewModel:
    async def complete(self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]) -> Reply:
        if any(isinstance(item, ContextNote) for item in messages):
            for item in messages:
                text = item.name if isinstance(item, ToolCall) else item.text
                print(f"  {type(item).__name__}: {text}")
        return Reply("收到。")


def observe(ctx: PluginContext) -> None:
    def show(event: ContextPrepared) -> None:
        print(f"输入估算 {event.input_tokens}/{event.input_limit}，"
              f"保留 {event.kept_turns} 轮，省略 {event.dropped_turns} 轮，"
              f"摘要 {event.summary_tokens} tokens")

    ctx.on(ContextPrepared, show)


async def main() -> None:
    session = Session()
    context = ContextBuilder(
        budget=ContextBudget(
            window_tokens=256, reserved_output_tokens=64, safety_margin_tokens=16,
            max_summary_tokens=64, max_tool_result_tokens=48,
        ),
        system=(SystemMessage("用中文简洁回答。"),),
        summarize=extractive_summary,
    )
    memory = Plugin("memory", before_model=lambda _: ContextNote("项目名：云雀", priority=5))
    stats = Plugin("stats", setup=observe)
    async with AgentRuntime(PreviewModel(), context=context, plugins=[stats]) as agent:
        for index in range(1, 5):
            await agent.run(f"第 {index} 天：完成接口设计、实现、测试与回归验证。", session=session)
        print("\n最后一次请求实际发给模型的消息：")
        await agent.run("请概括进展。", session=session, plugins=[memory])
    print(f"会话仍保留全部 {len(session.turns)} 轮，共 {len(session.history)} 条消息。")


if __name__ == "__main__":
    asyncio.run(main())

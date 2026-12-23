"""Offline: one runtime listener, a temporary context plugin and a per-run resource."""
import asyncio

from agent_runtime import (
    AgentRuntime,
    Message,
    ModelContext,
    Plugin,
    PluginContext,
    Reply,
    RunEnded,
    SystemMessage,
    ToolSpec,
)


class PreviewModel:
    async def complete(self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]) -> Reply:
        notes = [message.text for message in messages if isinstance(message, SystemMessage)]
        return Reply(" | ".join(notes) or "无附加上下文")


def audit(ctx: PluginContext) -> None:
    def report(event: RunEnded) -> None:
        print(f"  {event.run_id[:8]}: {event.status}")

    ctx.on(RunEnded, report)
    ctx.on_close(lambda: print("审计插件已卸载"))


def request_notes(ctx: PluginContext) -> None:
    # This closure belongs to only one invocation, not the shared Plugin value.
    steps: list[int] = []

    async def contribute(view: ModelContext) -> SystemMessage:
        steps.append(view.step)
        return SystemMessage("本轮提示：只列出结论。")

    ctx.before_model(contribute)
    ctx.on_close(lambda: print(f"  请求插件已释放，调用次数：{len(steps)}"))


async def main() -> None:
    style = Plugin("style", before_model=lambda _: SystemMessage("临时风格：用中文。"))
    notes = Plugin("notes", setup=request_notes)
    async with AgentRuntime(PreviewModel(), plugins=[Plugin("audit", setup=audit)]) as runtime:
        async with runtime.mount(style):
            print((await runtime.run("请求一", plugins=[notes])).text)
            print((await runtime.run("请求二")).text)
        print((await runtime.run("请求三")).text)


if __name__ == "__main__":
    asyncio.run(main())

"""Offline coding walkthrough: inspect a temporary file, review one edit, read back."""
import asyncio
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_runtime import Message, Reply, ToolCall, ToolResult, ToolSpec, UserMessage
from apps.cli.terminal import Terminal
from apps.shared import Settings, open_host
from plugins.coding import coding_plugin


class DemoModel:
    async def complete(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...],
    ) -> Reply | ToolCall:
        last = messages[-1]
        if isinstance(last, UserMessage):
            return ToolCall("check", "read", {"path": "demo.txt"})
        if isinstance(last, ToolResult):
            if last.call_id == "check" and last.text == "Hello, world!":
                return ToolCall("change", "edit", {
                    "path": "demo.txt", "edits": [{"oldText": "world", "newText": "Runtime"}],
                })
            if last.call_id == "change":
                return ToolCall("verify", "read", {"path": "demo.txt"})
            return Reply("工具读到：" + last.text)
        raise RuntimeError("unexpected model input")


async def demo(root: Path) -> None:
    path = root / "demo.txt"
    path.write_text("Hello, world!", encoding="utf-8")
    async with open_host(Settings(), model=DemoModel(), plugins=[coding_plugin(root)]) as host:
        cli = Terminal(host, "local", out=sys.stdout, err=sys.stderr)
        print("离线演示：核对提案，输入 /approve 或 /reject，再用 /quit 退出。", flush=True)
        await cli.send("将 demo.txt 中的 world 换成 Runtime。")
        await cli.interact(sys.stdin)
    print("临时文件内容：", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        asyncio.run(demo(Path(folder)))

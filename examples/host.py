"""Offline: review a durable memory proposal after restarting the host, then chat."""
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_runtime import (
    ChatRequest,
    ContextNote,
    Message,
    Reply,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from apps.cli.terminal import Terminal
from apps.shared import Settings, open_host

_QUESTION = "请记住周报项目是云雀。"


class DemoModel:
    async def complete(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...],
    ) -> Reply | ToolCall:
        last = messages[-1]
        if isinstance(last, ToolResult):
            return Reply("已保存。输入 /new，再问「周报项目是什么？」试试。")
        if isinstance(last, UserMessage) and last.text == _QUESTION:
            return ToolCall("save-1", "memory_save", arguments={"key": "周报项目", "value": "云雀"})
        for note in messages:
            if isinstance(note, ContextNote) and note.text.startswith("Saved facts: "):
                facts = json.loads(note.text.removeprefix("Saved facts: "))
                return Reply(f"周报项目：{facts['周报项目']}。")
        return Reply("没有召回周报项目。")


async def demo(root: Path) -> None:
    trace = root / "trace.jsonl"
    settings = Settings(
        session_dir=root / "sessions", trace_file=trace,
        memory_db=root / "memory.sqlite3", memory_writes=True,
    )
    async with open_host(settings, model=DemoModel()) as host:
        proposal = await host.chat.run(ChatRequest(_QUESTION), user_id="local")
        print(_QUESTION, proposal.status, flush=True)

    # Nothing is automatically approved on restart. Review the original logged proposal.
    async with open_host(settings, model=DemoModel()) as restarted:
        terminal = Terminal(restarted, "local", out=sys.stdout, err=sys.stderr)
        await terminal.history(proposal.session_id)
        await terminal.interact(sys.stdin)

    # Inspect best-effort telemetry only after the writer has drained.
    if trace.is_file():
        print("执行追踪：")
        for line in trace.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            print(row["run_id"], row["status"], f"{row['duration_ms']} ms")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(demo(Path(directory)))

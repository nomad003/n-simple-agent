"""One-shot and interactive clients of the same ChatRuntime used by HTTP."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO

from agent_runtime import ChatRequest, ChatResponse, ChatResume, ChatStarted, TextDelta
from apps.shared import Host, Settings, open_host
from apps.shared.wire import error_code, pending_data, response_data, session_data

_HELP = "/new  /resume ID  /history  /approve  /reject  /help  /quit"


def _safe(text: str) -> str:
    """Do not interpret terminal control sequences from a provider or tool."""
    return "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in text)


class Terminal:
    def __init__(self, host: Host, user: str, *, out: TextIO, err: TextIO) -> None:
        self.host = host
        self.user = user
        self.out, self.err = out, err
        self.session_id: str | None = None
        self.pending: ChatResume | None = None

    def _review(self, proposal: dict[str, Any]) -> None:
        print("待审批：", _safe(json.dumps(proposal, ensure_ascii=False)), file=self.err)
        print("交互模式输入 /approve 确认，或 /reject 拒绝。", file=self.err)

    async def history(self, session_id: str, *, as_json: bool = False) -> None:
        async with self.host.chat.sessions.open(self.user, session_id) as session:
            data = session_data(session)
            self.session_id = session.session_id
            proposal = session.pending
            self.pending = (
                ChatResume(session_id, proposal.run_id, proposal.call.call_id) if proposal else None
            )
        if as_json:
            print(json.dumps(data, ensure_ascii=False), file=self.out)
            return
        print(f"session: {self.session_id}", file=self.err)
        for message in data["messages"]:
            print(f"{message['role']}: {_safe(message['text'])}", file=self.out)
        if data["pending"] is not None:
            self._review(data["pending"])

    async def send(self, prompt: str, *, as_json: bool = False) -> None:
        request = ChatRequest(prompt, self.session_id)
        if as_json:
            result = await self.host.chat.run(request, user_id=self.user)
            self._finish(result, as_json=True)
            return
        preview: list[str] = []
        step = 0
        source = self.host.chat.stream(request, user_id=self.user)
        async with aclosing(source):
            async for event in source:
                if isinstance(event, ChatStarted):
                    if self.session_id is None:
                        print(f"session: {event.session_id}", file=self.err)
                    self.session_id = event.session_id
                elif isinstance(event, TextDelta):
                    if preview and step != event.step:
                        print(file=self.out)
                        preview.clear()
                    step = event.step
                    preview.append(event.text)
                    print(_safe(event.text), end="", flush=True, file=self.out)
                elif isinstance(event, ChatResponse):
                    if preview:
                        print(file=self.out)
                    self._finish(event, preview="".join(preview))

    def _finish(self, result: ChatResponse, *, as_json: bool = False, preview: str = "") -> None:
        self.session_id = result.session_id
        self.pending = result.resume_request() if result.pending else None
        if as_json:
            print(json.dumps(response_data(result), ensure_ascii=False), file=self.out)
        elif result.pending is not None:
            self._review(pending_data(result.pending))
        elif result.reply and result.reply != preview:
            print(_safe(result.reply), file=self.out)

    async def decide(self, *, approve: bool, as_json: bool = False) -> None:
        if self.pending is None:
            raise ValueError("no pending proposal")
        if approve:
            result = await self.host.approve(self.user, self.pending)
            self._finish(result, as_json=as_json)
        else:
            selector = self.pending
            await self.host.chat.reject(selector, user_id=self.user)
            self.pending = None
            if as_json:
                print(json.dumps({"status": "rejected", "run_id": selector.run_id,
                                  "session_id": selector.session_id}), file=self.out)
            else:
                print("已拒绝。", file=self.out)

    async def interact(self, stdin: TextIO) -> None:
        print(_HELP, file=self.err)
        while True:
            print("> ", end="", file=self.err, flush=True)
            line = await asyncio.to_thread(stdin.readline)
            if not line or line.strip() in ("/quit", "/exit"):
                return
            text = line.strip()
            if not text:
                continue
            try:
                async with asyncio.timeout(self.host.timeout):
                    if text == "/new":
                        self.session_id = self.pending = None
                    elif text.startswith("/resume "):
                        await self.history(text.partition(" ")[2].strip())
                    elif text == "/history" and self.session_id is not None:
                        await self.history(self.session_id)
                    elif text in ("/approve", "/reject") and self.pending is not None:
                        await self.decide(approve=text == "/approve")
                    elif text.startswith("/"):
                        print(_HELP, file=self.err)
                    elif self.pending is not None:
                        print("请先 /approve 或 /reject，或用 /new 开始新会话。", file=self.err)
                    else:
                        await self.send(text)
            except Exception as exc:  # noqa: BLE001 - report a safe code and keep the REPL usable.
                print(f"error: {error_code(exc)[1]}", file=self.err)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-chat", description="Interactive by default.")
    parser.add_argument("prompt", nargs="*")
    parser.add_argument("--offline", action="store_true", help="Use the local echo model.")
    parser.add_argument("--json", action="store_true", help="One JSON result for a single action.")
    parser.add_argument("--session", help="Continue an existing local session ID.")
    parser.add_argument("--session-dir", type=Path, help="Persist chats across invocations.")
    parser.add_argument("--trace-file", type=Path, help="Append metadata-only JSONL traces.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--history", action="store_true")
    actions.add_argument("--approve", nargs=2, metavar=("RUN_ID", "CALL_ID"))
    actions.add_argument("--reject", nargs=2, metavar=("RUN_ID", "CALL_ID"))
    return parser


async def _run(args: argparse.Namespace, settings: Settings) -> None:
    async with open_host(settings) as host:
        terminal = Terminal(host, "local", out=sys.stdout, err=sys.stderr)
        terminal.session_id = args.session
        async with asyncio.timeout(host.timeout):
            if args.approve or args.reject:
                terminal.pending = ChatResume(args.session, *(args.approve or args.reject))
                await terminal.decide(approve=bool(args.approve), as_json=args.json)
                return
            if args.prompt:
                await terminal.send(" ".join(args.prompt), as_json=args.json)
                if terminal.pending and settings.session_dir is None:
                    print("未执行工具。单次请求需要 --session-dir 才能保留提案。", file=sys.stderr)
                return
            if args.session:
                await terminal.history(args.session, as_json=args.json)
                if args.history:
                    return
        await terminal.interact(sys.stdin)


def main() -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = _parser()
    args = parser.parse_args()
    if (args.approve or args.reject or args.history) and (not args.session or args.prompt):
        parser.error("history and decisions require --session and no prompt")
    if args.json and not (args.approve or args.reject or args.history or args.prompt):
        parser.error("--json requires a one-shot action")
    try:
        settings = Settings.from_env(offline=args.offline)
        settings = replace(
            settings, session_dir=args.session_dir or settings.session_dir,
            trace_file=args.trace_file or settings.trace_file,
        )
    except ValueError:
        parser.error("invalid model or host configuration; use --offline for echo")
    if args.session and settings.session_dir is None:
        parser.error("--session requires --session-dir or AGENT_SESSION_DIR")
    try:
        asyncio.run(_run(args, settings))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - never print credentials or provider payloads.
        print(f"error: {error_code(exc)[1]}", file=sys.stderr)
        return 1
    return 0

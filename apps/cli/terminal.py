"""One-shot and interactive clients of the same ChatRuntime used by HTTP."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO

from agent_runtime import (
    ChatRequest,
    ChatResponse,
    ChatResume,
    ChatStarted,
    MessageAdded,
    Plugin,
    TextDelta,
    ToolCall,
)
from apps.shared import ChatTimeout, ConfigError, Host, Settings, open_host
from apps.shared.wire import error_code, pending_data, response_data, session_data
from plugins.coding import DEFAULT_TOOLS, coding_plugin

_HELP = "/new  /resume ID  /history  /tools  /approve  /reject  /help  /quit"


def _safe(text: str) -> str:
    """Do not interpret terminal control sequences from a provider or tool."""
    return "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in text)


def _error(exc: Exception) -> str:
    if isinstance(exc, ChatTimeout):
        if exc.total:
            return f"error: timeout（整轮已达 {exc.seconds:g} 秒，可调高 --turn-timeout）"
        return f"error: timeout（连续 {exc.seconds:g} 秒没有新进展，可调高 --timeout）"
    code = error_code(exc)[1]
    if code == "timeout":
        return "error: timeout（上游请求或本地操作超时）"
    return f"error: {code}"


class Terminal:
    def __init__(self, host: Host, user: str, *, out: TextIO, err: TextIO) -> None:
        self.host = host
        self.user = user
        self.out, self.err = out, err
        self.session_id: str | None = None
        self.pending: ChatResume | None = None

    def tools(self, *, as_json: bool = False) -> None:
        specs = self.host.tool_specs(self.user)
        if as_json:
            print(json.dumps({"tools": [s.name for s in specs]}), file=self.out)
        elif not specs:
            print("tools: (none)", file=self.out)
        else:
            for spec in specs:
                print(f"{_safe(spec.name)}: {_safe(spec.description)}", file=self.out)

    def _review(self, proposal: dict[str, Any]) -> None:
        if proposal["name"] in ("powershell", "bash"):
            print("注意：命令以当前用户权限执行，不限于工作目录。", file=self.err)
        print("待审批：", _safe(json.dumps(proposal, ensure_ascii=False)), file=self.err)
        print("交互模式输入 /approve 确认，或 /reject 拒绝。", file=self.err)

    async def history(self, session_id: str, *, as_json: bool = False) -> None:
        async with (
            asyncio.timeout(self.host.timeout),
            self.host.chat.sessions.open(self.user, session_id) as session,
        ):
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
        response = None
        try:
            async with aclosing(source):
                async for event in source:
                    if isinstance(event, ChatStarted):
                        if self.session_id is None:
                            print(f"session: {event.session_id}", file=self.err)
                        self.session_id = event.session_id
                    elif isinstance(event, TextDelta):
                        if preview and step != event.step:
                            if not preview[-1].endswith("\n"):
                                print(file=self.out, flush=True)
                            preview.clear()
                        step = event.step
                        preview.append(event.text)
                        print(_safe(event.text), end="", flush=True, file=self.out)
                    elif isinstance(event, ChatResponse):
                        response = event
        finally:
            # Even a failed or cancelled stream must end its line before stderr / the prompt.
            if preview and not preview[-1].endswith("\n"):
                print(file=self.out, flush=True)
        if response is None:
            raise RuntimeError("chat stream ended without a response")
        self._finish(response, preview="".join(preview))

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
            async with asyncio.timeout(self.host.timeout):
                await self.host.chat.reject(selector, user_id=self.user)
            self.pending = None
            if as_json:
                print(json.dumps({"status": "rejected", "run_id": selector.run_id,
                                  "session_id": selector.session_id}), file=self.out)
            else:
                print("已拒绝。", file=self.out)

    async def interact(self, stdin: TextIO) -> None:
        names = ", ".join(_safe(spec.name) for spec in self.host.tool_specs(self.user))
        print(f"tools: {names or '(none)'}", file=self.err)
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
                if text == "/new":
                    self.session_id = self.pending = None
                elif text == "/tools":
                    self.tools()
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
                print(_error(exc), file=self.err)


def _selection(value: str) -> tuple[str, ...]:
    selected = tuple(item.strip() for item in value.split(","))
    if len(set(selected)) != len(selected) or set(selected).difference(DEFAULT_TOOLS):
        raise argparse.ArgumentTypeError("expected unique names from " + ",".join(DEFAULT_TOOLS))
    return selected


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-chat", description="Interactive by default.", allow_abbrev=False,
    )
    parser.add_argument("prompt", nargs="*")
    parser.add_argument("--config", type=Path, help="Model config file (default: ./agent.toml).")
    parser.add_argument("--offline", action="store_true", help="Ignore model config; use echo.")
    parser.add_argument("--json", action="store_true", help="One JSON result for a single action.")
    parser.add_argument("--session", help="Continue an existing local session ID.")
    parser.add_argument("--session-dir", type=Path, help="Persist chats across invocations.")
    parser.add_argument("--trace-file", type=Path, help="Append metadata-only JSONL traces.")
    parser.add_argument("--timeout", "--idle-timeout", type=float, metavar="SECONDS",
                        help="Max wait for the next chat event (AGENT_TIMEOUT, default 120).")
    parser.add_argument("--turn-timeout", type=float, metavar="SECONDS",
                        help="Optional total time limit per request (AGENT_TURN_TIMEOUT).")
    parser.add_argument(
        "--auto-approve", action="store_true",
        help="Run enabled coding tools without asking for this process. Shell is not sandboxed.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tools", type=_selection, metavar="NAMES",
                           help="Use only these coding tools: " + ",".join(DEFAULT_TOOLS))
    selection.add_argument("--no-tools", dest="tools", action="store_const", const=(),
                           help="Disable all model tools for this invocation.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--list-tools", action="store_true", help="Show tools without a request.")
    actions.add_argument("--history", action="store_true")
    actions.add_argument("--approve", nargs=2, metavar=("RUN_ID", "CALL_ID"))
    actions.add_argument("--reject", nargs=2, metavar=("RUN_ID", "CALL_ID"))
    return parser


def _local_plugins(
    settings: Settings, tools: tuple[str, ...], *, progress: TextIO | None, auto_approve: bool,
) -> tuple[Plugin, ...]:
    plugins = []
    if tools:
        private = os.environ.get("AGENT_PROVIDERS_FILE")
        paths = (settings.trace_file, settings.session_dir, settings.memory_db)
        protected = [p for p in paths if p is not None]
        if private:
            protected.append(Path(private).expanduser())
        plugins.append(coding_plugin(
            Path.cwd(), tools=tools, protected=protected, auto_approve=auto_approve,
        ))
    if progress is not None:
        def observe(event: MessageAdded) -> None:
            if isinstance(event.message, ToolCall):
                print(f"tool: {_safe(event.message.name)}", file=progress, flush=True)

        plugins.append(Plugin("terminal", setup=lambda ctx: ctx.on(MessageAdded, observe)))
    return tuple(plugins)


async def _run(args: argparse.Namespace, settings: Settings) -> None:
    selected = DEFAULT_TOOLS if args.tools is None else args.tools
    if args.tools is not None:
        # An explicit allowlist must not be widened by optional tools in the environment.
        settings = replace(settings, skills_dir=None, memory_writes=False)
    local = _local_plugins(
        settings, selected, progress=None if args.json else sys.stderr,
        auto_approve=args.auto_approve,
    )
    async with open_host(settings, plugins=local) as host:
        terminal = Terminal(host, "local", out=sys.stdout, err=sys.stderr)
        if args.list_tools:
            terminal.tools(as_json=args.json)
            return
        if args.auto_approve and not (args.history or args.reject) and settings.max_steps > 1:
            if {"powershell", "bash"}.intersection(selected):
                print("--auto-approve：已启用的编程工具免确认，Shell 不受工作目录限制。",
                      file=sys.stderr)
            elif {"edit", "write"}.intersection(selected):
                print("--auto-approve：文件修改免确认。", file=sys.stderr)
        terminal.session_id = args.session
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
    if args.list_tools and (args.prompt or args.session):
        parser.error("--list-tools takes no prompt or session")
    one_shot = args.approve or args.reject or args.history or args.list_tools or args.prompt
    if args.json and not one_shot:
        parser.error("--json requires a one-shot action")
    try:
        overrides = {}
        if args.timeout is not None:
            overrides["AGENT_TIMEOUT"] = str(args.timeout)
        if args.turn_timeout is not None:
            overrides["AGENT_TURN_TIMEOUT"] = str(args.turn_timeout)
        settings = Settings.load(
            args.config, env={**os.environ, **overrides}, offline=args.offline or args.list_tools,
        )
        settings = replace(
            settings, session_dir=args.session_dir or settings.session_dir,
            trace_file=args.trace_file or settings.trace_file,
        )
    except ConfigError as exc:
        parser.error(str(exc))
    except ValueError:
        parser.error("invalid model or host configuration; use --offline for echo")
    if args.session and settings.session_dir is None:
        parser.error("--session requires --session-dir or AGENT_SESSION_DIR")
    try:
        asyncio.run(_run(args, settings))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - never print credentials or provider payloads.
        print(_error(exc), file=sys.stderr)
        return 1
    return 0

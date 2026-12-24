"""The local terminal's default shell tool, including actual timeout and cancellation."""
import asyncio
import os
import shlex
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from agent_runtime import (
    ChatRequest,
    Plugin,
    Reply,
    ToolCall,
    ToolDenied,
    ToolPermission,
    ToolResult,
)
from apps.shared import Settings, open_host
from plugins.coding import coding_plugin

WINDOWS = sys.platform == "win32"
SHELL = "powershell" if WINDOWS else "bash"


class Command:
    def __init__(self, **args):
        self.args = args
        self.result = None
        self.calls = 0

    async def complete(self, messages, tools):
        self.calls += 1
        if isinstance(messages[-1], ToolResult):
            self.result = messages[-1].text
            return Reply("done")
        return ToolCall("x", SHELL, arguments=self.args)


class ShellTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="work space-"))).resolve()
        self.plugin = coding_plugin(self.root)

    async def approved(self, command, **options):
        model = Command(command=command, **options)
        async with open_host(Settings(), model=model, plugins=[self.plugin]) as host:
            result = await host.chat.run(ChatRequest("q"), user_id="local")
            self.assertEqual(result.status, "waiting_approval")
            self.assertEqual(result.pending.call.arguments_dict(), model.args)
            final = await host.approve("local", result.resume_request())
        self.assertEqual(final.reply, "done")
        self.assertEqual(model.calls, 2)
        return model.result

    async def test_directory_and_listing_work_out_of_the_box_with_real_shell(self):
        (self.root / "你好.txt").write_text("unused", encoding="utf-8")
        cwd = Path.cwd()
        inspect = "(Get-Location).Path" if WINDOWS else "pwd"
        listing = "Get-ChildItem -Name" if WINDOWS else "ls"
        for command, expected in ((inspect, str(self.root)), (listing, "你好.txt")):
            model = Command(command=command)
            async with open_host(Settings(), model=model, plugins=[self.plugin]) as host:
                final = await host.chat.run(ChatRequest("q"), user_id="local")
            self.assertEqual(final.status, "completed")
            self.assertIn(expected, model.result)
            self.assertEqual(Path.cwd(), cwd)

    async def test_compound_commands_environment_expansion_and_redirects_are_not_read_only(self):
        marker = self.root / "unexpected"
        for command in (
            "pwd; echo test > unexpected", "pwd\necho test > unexpected", "pwd > unexpected",
            "ls | echo test", "echo $HOME", "Get-ChildItem ..", "Get-Location; exit 0",
        ):
            with self.subTest(command=command):
                model = Command(command=command)
                async with open_host(Settings(), model=model, plugins=[self.plugin]) as host:
                    result = await host.chat.run(ChatRequest("q"), user_id="local")
                    self.assertEqual(result.status, "waiting_approval")
                    await host.chat.reject(result.resume_request(), user_id="local")
                self.assertEqual(model.calls, 1)
                self.assertFalse(marker.exists())

    async def test_deny_policy_prevents_even_an_inspection(self):
        guard = Plugin("deny", tool_policy=lambda _: ToolPermission.DENY)
        model = Command(command="pwd")
        async with open_host(Settings(), model=model, plugins=[self.plugin, guard]) as host:
            with self.assertRaises(ToolDenied):
                await host.chat.run(ChatRequest("q"), user_id="local")
        self.assertIsNone(model.result)

    async def test_both_output_streams_exit_code_and_unicode_survive(self):
        command = (
            "Write-Output '你好'; [Console]::Error.WriteLine('error-line'); exit 7"
            if WINDOWS else "printf '你好\\n'; printf 'error-line\\n' >&2; exit 7"
        )
        output = await self.approved(command)
        self.assertIn("你好", output)
        self.assertIn("error-line", output)
        self.assertIn("exited with code 7", output)
        native = "cmd.exe /c exit 5" if WINDOWS else "bash -c 'exit 5'"
        self.assertIn("exited with code 5", await self.approved(native))

    async def test_shell_does_not_inherit_secrets_or_process_hooks(self):
        command = (
            "Write-Output ('OK' + $env:LLM_API_KEY + $env:AGENT_HTTP_TOKEN + $env:PYTHONPATH)"
            if WINDOWS else 'echo "OK$LLM_API_KEY$AGENT_HTTP_TOKEN$PYTHONPATH"'
        )
        with patch.dict(os.environ, LLM_API_KEY="hidden", AGENT_HTTP_TOKEN="hidden",
                        PYTHONPATH="hidden"):
            output = await self.approved(command)
        self.assertEqual(output.strip(), "OK")

    async def test_output_is_drained_in_chunks_but_only_the_tail_is_retained(self):
        command = (
            "'start'; 'a' * 262144; 'end-marker'" if WINDOWS else
            "printf 'start%0262144dend-marker' 0"
        )
        output = await self.approved(command)
        self.assertIn("truncated", output)
        self.assertNotIn("start", output)
        self.assertIn("end-marker", output)
        self.assertLessEqual(len(output.encode()), 50 * 1024 + 100)
        lines = await self.approved("1..2100" if WINDOWS else "printf '%d\\n' {1..2100}")
        self.assertEqual(lines.splitlines()[1], "101")
        self.assertEqual(lines.splitlines()[-1], "2100")

    async def test_timeout_stops_waiting_and_returns_feedback_to_model(self):
        command = "Start-Sleep -Seconds 15" if WINDOWS else "sleep 15"
        async with asyncio.timeout(7):
            result = await self.approved(command, timeout=0.2)
        self.assertIn("timed out", result)

    async def test_cancellation_reaps_the_shell_and_a_running_child(self):
        (self.root / "child.py").write_text(
            "from pathlib import Path\nimport time\nPath('started').touch()\n"
            "time.sleep(0.8)\nPath('late').touch()\n", encoding="utf-8",
        )
        if WINDOWS:
            python = "'" + sys.executable.replace("'", "''") + "'"
            cmd = f"& {python} -I -S child.py; Write-Output finished"
        else:
            cmd = f"{shlex.quote(sys.executable)} -I -S child.py; echo finished"
        model = Command(command=cmd)
        async with open_host(Settings(), model=model, plugins=[self.plugin]) as host:
            waiting = await host.chat.run(ChatRequest("q"), user_id="local")
            selector = waiting.resume_request()
            task = asyncio.create_task(host.approve("local", selector))
            async with asyncio.timeout(8):
                while not (self.root / "started").exists():
                    if task.done():
                        self.fail(f"shell returned early: {task.result()}")
                    await asyncio.sleep(0.02)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            async with host.chat.sessions.open("local", selector.session_id) as session:
                self.assertEqual(session.turns[selector.run_id].status, "cancelled")
                self.assertIsNone(session.pending)
        await asyncio.sleep(1)
        self.assertFalse((self.root / "late").exists())
        self.assertEqual(model.calls, 1)

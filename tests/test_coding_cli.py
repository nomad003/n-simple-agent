"""Only the local CLI opts into workspace tools. Inventory comes from the live registry."""
import io
import json
import os
import subprocess
import sys
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import apps
from agent_runtime import ChatRequest, Reply, ToolCall, ToolResult
from apps.cli.terminal import _parser, _run
from apps.shared import Settings, open_host

SHELL = "powershell" if sys.platform == "win32" else "bash"
EXPECTED = ["read", SHELL, "edit", "write"]


class TerminalToolsTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.env = {
            k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "AGENT_", "PI_"))
        }
        self.env["PYTHONPATH"] = str(Path(apps.__file__).parents[1])

    def invoke(self, *args, stdin=""):
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "apps.cli", *args],
            env=self.env, cwd=self.root, input=stdin, text=True, encoding="utf-8",
            timeout=15, check=False, capture_output=True,
        )

    def test_local_inventory_and_slash_command_do_not_require_a_provider(self):
        listing = self.invoke("--list-tools", "--json")
        self.assertEqual(listing.returncode, 0, listing.stderr)
        self.assertEqual(json.loads(listing.stdout), {"tools": EXPECTED})
        self.assertEqual(listing.stderr, "")
        repl = self.invoke("--offline", stdin="/tools\n/quit\n")
        self.assertEqual(repl.returncode, 0, repl.stderr)
        self.assertIn("tools: " + ", ".join(EXPECTED), repl.stderr)
        self.assertEqual([s.partition(":")[0] for s in repl.stdout.splitlines()], EXPECTED)
        self.assertNotIn("session:", repl.stderr)
        self.assertNotIn("[echo]", repl.stdout)
        self.assertFalse(any(self.root.iterdir()))

    def test_selection_cannot_be_widened_by_optional_tools(self):
        skills = self.root / "skills"
        skills.mkdir()
        (skills / "SKILL.md").write_text(
            "---\nname: demo\ndescription: A demo\n---\nHello", encoding="utf-8",
        )
        self.env.update(AGENT_MEMORY_DB="memory.sqlite3", AGENT_MEMORY_WRITES="true",
                        AGENT_SKILLS_DIR=str(skills))
        for args, expected in (
            ((), [*EXPECTED, "load_skill", "memory_save", "memory_forget"]),
            (("--no-tools",), []), (("--tools", "read"), ["read"]),
            (("--tools", "edit,write"), ["edit", "write"]),
        ):
            result = self.invoke("--list-tools", "--json", *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), {"tools": expected})
        self.env.update(AGENT_MAX_STEPS="1")
        listing = self.invoke("--list-tools", "--json")
        self.assertEqual(json.loads(listing.stdout), {"tools": []})

    def test_reject_invalid_or_ambiguous_options(self):
        with redirect_stderr(io.StringIO()):
            for args in (
                ["--tools", "missing"], ["--tools", ""], ["--tools", "read,read"], ["--auto"],
                ["--no-tools", "--tools", "read"], ["--list-tools", "--approve", "r", "c"],
            ):
                with self.assertRaises(SystemExit):
                    _parser().parse_args(args)


class TerminalAgentTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(chdir(self.root))

    async def test_default_local_tools_reach_the_model_and_approval_uses_original_args(self):
        class Model:
            def __init__(self):
                self.inputs = []

            async def complete(self, messages, tools):
                self.inputs.append((messages, [tool.name for tool in tools]))
                if len(self.inputs) == 1:
                    return ToolCall("w", "write", {"path": "demo.txt", "content": "scratch"})
                if len(self.inputs) == 2:
                    return ToolCall("r", "read", {"path": "demo.txt"})
                return Reply("observed: " + messages[-1].text)

        model = Model()

        def local(settings, plugins):
            return open_host(settings, plugins=plugins, model=model)

        out, err = io.StringIO(), io.StringIO()
        with (
            patch("apps.cli.terminal.open_host", side_effect=local),
            patch("sys.stdin", io.StringIO("create\n/approve\n/quit\n")),
            redirect_stdout(out), redirect_stderr(err),
        ):
            await _run(_parser().parse_args([]), Settings())
        self.assertTrue(all(tools == EXPECTED for _, tools in model.inputs))
        self.assertEqual((self.root / "demo.txt").read_bytes(), b"scratch")
        self.assertIn("待审批", err.getvalue())
        self.assertIn('"content": "scratch"', err.getvalue())
        self.assertEqual(err.getvalue().count("tool: write"), 1)
        self.assertEqual(err.getvalue().count("tool: read"), 1)
        self.assertEqual(out.getvalue(), "observed: scratch\n")
        self.assertEqual(model.inputs[-1][0][-1], ToolResult("r", "scratch"))

    async def test_auto_approve_runs_new_coding_calls_without_interactive_confirmation(self):
        command = "Write-Output 'shell-ok'" if sys.platform == "win32" else "echo shell-ok"
        actions = iter((
            ToolCall("w", "write", {"path": "demo.txt", "content": "before"}),
            ToolCall("e", "edit", {"path": "demo.txt", "edits": [
                {"oldText": "before", "newText": "after"},
            ]}),
            ToolCall("s", SHELL, {"command": command}),
        ))

        class Model:
            async def complete(self, messages, tools):
                if isinstance(messages[-1], ToolResult) and messages[-1].call_id == "s":
                    return Reply(messages[-1].text.strip())
                return next(actions)

        def local(settings, plugins):
            return open_host(settings, plugins=plugins, model=Model())

        out, err = io.StringIO(), io.StringIO()
        with (
            patch("apps.cli.terminal.open_host", side_effect=local),
            patch("sys.stdin", io.StringIO("go\n/quit\n")),
            redirect_stdout(out), redirect_stderr(err),
        ):
            await _run(_parser().parse_args(["--auto-approve"]), Settings())
        self.assertEqual((self.root / "demo.txt").read_bytes(), b"after")
        self.assertEqual(out.getvalue(), "shell-ok\n")
        self.assertIn("--auto-approve", err.getvalue())
        self.assertNotIn("待审批", err.getvalue())

    async def test_auto_approve_preserves_allowlist_and_json_stdout(self):
        class Model:
            async def complete(self, messages, tools):
                self.visible = [t.name for t in tools]
                if isinstance(messages[-1], ToolResult):
                    return Reply("saved")
                return ToolCall("w", "write", {"path": "a.txt", "content": "ok"})

        model = Model()
        args = _parser().parse_args(["--auto-approve", "--tools", "write", "--json", "go"])
        out, err = io.StringIO(), io.StringIO()
        with (
            patch("apps.cli.terminal.open_host", side_effect=lambda settings, plugins:
                  open_host(settings, plugins=plugins, model=model)),
            redirect_stdout(out), redirect_stderr(err),
        ):
            await _run(args, Settings())
        self.assertEqual(model.visible, ["write"])
        self.assertEqual((self.root / "a.txt").read_bytes(), b"ok")
        self.assertEqual(json.loads(out.getvalue())["status"], "completed")
        self.assertIn("--auto-approve", err.getvalue())
        self.assertNotIn("Shell", err.getvalue())

    async def test_filtered_tools_do_not_leak_in_prompt_or_raw_result_on_json_stdout(self):
        class Model:
            async def complete(self, messages, tools):
                self.visible = [t.name for t in tools]
                self.instruction = messages[0].text
                if isinstance(messages[-1], ToolResult):
                    return Reply("ok")
                return ToolCall("c", "read", {"path": "input.txt"})

        model = Model()
        (self.root / "input.txt").write_bytes(b"raw result")
        args = _parser().parse_args(["--tools", "read", "--json", "hello"])
        out, err = io.StringIO(), io.StringIO()
        with (
            patch("apps.cli.terminal.open_host", side_effect=lambda settings, plugins:
                  open_host(settings, plugins=plugins, model=model)),
            redirect_stdout(out), redirect_stderr(err),
        ):
            await _run(args, Settings())
        self.assertEqual(model.visible, ["read"])
        guidance = model.instruction.partition("Available workspace tools: ")[2].lower()
        self.assertIn("read", guidance)
        for disabled in (SHELL, "edit", "write"):
            self.assertNotIn(disabled, guidance)
        self.assertEqual(json.loads(out.getvalue())["reply"], "ok")
        self.assertNotIn("raw result", out.getvalue())
        self.assertEqual(err.getvalue(), "")

    async def test_shared_host_does_not_enable_workspace_tools(self):
        class Inspect:
            async def complete(self, messages, tools):
                self.tools = tools
                self.messages = messages
                return Reply("ok")

        model = Inspect()
        async with open_host(Settings(), model=model) as host:
            self.assertEqual(host.tool_specs("alice"), ())
            await host.chat.run(ChatRequest("q"), user_id="alice")
        self.assertEqual(model.tools, ())
        self.assertNotIn(str(self.root), repr(model.messages))

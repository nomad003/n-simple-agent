"""Shared composition, scoped approval decisions and the stdlib terminal."""
import asyncio
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock

from agent_runtime import (
    AgentRuntime,
    ChatRequest,
    ChatSessionNotFound,
    ContextNote,
    Plugin,
    Reply,
    SessionConflict,
    TextChunk,
    Tool,
    ToolApprovalRequired,
    ToolCall,
    ToolPermission,
    ToolSpec,
    UserMessage,
)
from apps.cli.terminal import Terminal
from apps.shared import Settings, open_host
from plugins.memory import MemoryStore


class Sequence:
    def __init__(self, *items):
        self.items = iter(items)

    async def complete(self, messages, tools):
        return next(self.items)


class ConfigurationTests(TestCase):
    def test_empty_or_explicit_offline_does_not_use_provider_settings(self):
        self.assertEqual(Settings.from_env({}), Settings())
        env = {"LLM_API_KEY": "secret", "LLM_API_BASE": "https://host/v1", "LLM_MODEL": "demo"}
        self.assertEqual(Settings.from_env(env, offline=True), Settings())
        settings = Settings.from_env(env)
        self.assertEqual(settings.model, "demo")
        self.assertNotIn("secret", repr(settings))
        self.assertNotIn("host/v1", repr(settings))
        self.assertIsNone(settings.session_dir)
        self.assertIsNone(settings.trace_file)
        self.assertFalse(settings.memory_writes)

    def test_reject_ambiguous_or_unsafe_settings(self):
        for values in (
            {"LLM_API_KEY": "secret"}, {"LLM_MODEL": "model"}, {"LLM_API_BASE": "https://host"},
            {"LLM_MODEL": "m", "LLM_API_KEY": "s", "LLM_API_BASE": "http://remote.test/v1"},
            {"LLM_MODEL": "m", "LLM_API_KEY": "s", "LLM_API_BASE": "https://host:bad"},
            {"LLM_MODEL": "m", "LLM_API_KEY": "one\ntwo"}, {"AGENT_MAX_INPUT_TOKENS": "0"},
            {"AGENT_MEMORY_WRITES": "true"}, {"AGENT_MEMORY_WRITES": "perhaps"},
            {"AGENT_MAX_STEPS": "0"}, {"AGENT_TIMEOUT": "nan"}, {"AGENT_CONTEXT_TURNS": "-1"},
            {"AGENT_SESSION_DIR": "sessions", "AGENT_TRACE_FILE": "sessions/x.jsonl"},
            {"AGENT_MEMORY_DB": "file", "AGENT_TRACE_FILE": "file"},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Settings.from_env(values)

    def test_console_json_resume_and_history_in_separate_processes(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("AGENT_", "LLM_"))}
        env.update(LLM_API_KEY="must-not-be-used", PYTHONUTF8="1")
        # Preserve the package import location even when running tests from a wheel.
        import apps

        env["PYTHONPATH"] = str(Path(apps.__file__).parents[1])
        with TemporaryDirectory() as directory:
            def invoke(*args):
                return subprocess.run(
                    [sys.executable, "-B", "-m", "apps.cli", "--offline", "--json",
                     "--session-dir", "sessions", "--trace-file", "trace.jsonl", *args],
                    cwd=directory, env=env, capture_output=True, encoding="utf-8",
                    timeout=15, check=False,
                )

            first = invoke("你好")
            self.assertEqual(first.returncode, 0, first.stderr)
            result = json.loads(first.stdout)
            self.assertEqual(result["reply"], "[echo] 你好")
            second = invoke("--session", result["session_id"], "again")
            self.assertEqual(json.loads(second.stdout)["reply"], "[echo] again")
            history = invoke("--history", "--session", result["session_id"])
            self.assertEqual([row["text"] for row in json.loads(history.stdout)["messages"]], [
                "你好", "[echo] 你好", "again", "[echo] again",
            ])
            bad = invoke("--history", "--session", "no-such-session")
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(bad.stdout, "")
            self.assertIn("session_not_found", bad.stderr)
            self.assertNotIn("must-not-be-used", bad.stderr)
            lines = (Path(directory) / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line)["status"] for line in lines], ["completed"] * 2)


class HostTests(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = Settings(session_dir=self.root / "sessions")
        self.execute = AsyncMock(return_value="raw tool output")
        self.plugin = Plugin("tools", (
            Tool(ToolSpec("note", "note"), self.execute, ToolPermission.REQUIRE_APPROVAL),
        ))
        self.first = ToolCall("c1", "note", "one")
        self.second = ToolCall("c2", "note", "two")

    async def test_each_approval_authorizes_just_one_call_across_restarts(self):
        model = Sequence(self.first, self.second, Reply("done"))
        async with open_host(self.settings, model=model, plugins=[self.plugin]) as host:
            pending = await host.chat.run(ChatRequest("q"), user_id="alice")
            first = pending.resume_request()
        self.execute.assert_not_awaited()
        async with open_host(self.settings, model=model, plugins=[self.plugin]) as host:
            with self.assertRaises(ChatSessionNotFound):
                await host.approve("bob", first)
            second = await host.approve("alice", first)
            self.assertEqual(second.status, "waiting_approval")
            self.assertEqual(second.pending.call, self.second)
            self.execute.assert_awaited_once_with("one")
            with self.assertRaises(SessionConflict):
                await host.approve("alice", first)
            result = await host.approve("alice", second.resume_request())
            self.assertEqual(result.reply, "done")
            self.assertEqual(result.run_id, first.run_id)
            self.assertEqual(self.execute.await_count, 2)

    async def test_concurrent_grants_are_task_local_even_when_call_ids_match(self):
        async def policy(call):
            await asyncio.sleep(0)  # Force the two authorizations to overlap.
            return ToolPermission.REQUIRE_APPROVAL

        class Propose:
            async def complete(self, messages, tools):
                if isinstance(messages[-1], UserMessage):
                    return ToolCall("same-call", "note", messages[-1].text)
                return Reply("done")

        plugins = [self.plugin, Plugin("gate", tool_policy=policy)]
        async with open_host(Settings(), model=Propose(), plugins=plugins) as host:
            first, second = await asyncio.gather(*(
                host.chat.run(ChatRequest(owner), user_id=owner) for owner in ("alice", "bob")
            ))
            # Passing the selector to Chat is not consent, even on a Host with an approver.
            paused = await host.chat.run(first.resume_request(), user_id="alice")
            self.assertEqual(paused.pending, first.pending)
            self.execute.assert_not_awaited()
            a, b = await asyncio.gather(
                host.approve("alice", first.resume_request()),
                host.approve("bob", second.resume_request()),
            )
            self.assertEqual((a.reply, b.reply), ("done", "done"))
            self.assertCountEqual([call.args[0] for call in self.execute.await_args_list], [
                "alice", "bob",
            ])

    async def test_offline_continuation_does_not_echo_private_tool_results(self):
        async with open_host(self.settings, model=Sequence(self.first), plugins=[self.plugin]) as h:
            pending = await h.chat.run(ChatRequest("q"), user_id="local")
        async with open_host(self.settings, plugins=[self.plugin]) as h:
            result = await h.approve("local", pending.resume_request())
            self.assertEqual(result.status, "completed")
            self.assertNotIn("raw tool output", result.reply)
        self.execute.assert_awaited_once_with("one")

    async def test_approver_can_defer_but_cannot_execute_without_a_session(self):
        def defer(request):
            raise ToolApprovalRequired("no active UI")

        agent = AgentRuntime(Sequence(self.first), plugins=[self.plugin], approve_tool=defer)
        with self.assertRaises(ToolApprovalRequired):
            await agent.run("ask")
        self.execute.assert_not_awaited()

    async def test_terminal_interaction_can_review_reject_approve_and_switch_sessions(self):
        out, err = io.StringIO(), io.StringIO()
        model = Sequence(self.first, self.second, Reply("saved"), Reply("fresh"))
        async with open_host(self.settings, model=model, plugins=[self.plugin]) as host:
            cli = Terminal(host, "local", out=out, err=err)
            await cli.send("first")
            session_id = cli.session_id
            self.assertIn("one", err.getvalue())
            self.execute.assert_not_awaited()
            await cli.interact(io.StringIO(
                f"/new\n/resume {session_id}\n/reject\nsecond\n"
                "/approve\n/history\n/new\nhi\n/quit\n"
            ))
            self.assertNotEqual(session_id, cli.session_id)
        self.execute.assert_awaited_once_with("two")
        self.assertIn("已拒绝", out.getvalue())
        self.assertIn("assistant: saved", out.getvalue())
        self.assertIn("fresh", out.getvalue())
        self.assertNotIn("raw tool output", out.getvalue())

    async def test_cli_prints_streamed_answer_once_and_escapes_terminal_controls(self):
        out, err = io.StringIO(), io.StringIO()
        async with open_host(Settings()) as host:
            cli = Terminal(host, "local", out=out, err=err)
            await cli.send("alpha\x1b[31m")
            self.assertEqual(out.getvalue(), "[echo] alpha\\x1b[31m\n")
            self.assertNotIn("\x1b", out.getvalue())
            self.assertIn("session:", err.getvalue())

    async def test_model_failure_shows_only_public_code_and_repl_recovers(self):
        class FailsOnce:
            calls = 0

            async def stream(self, messages, tools):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("private provider diagnostic")
                yield TextChunk("preview")
                yield Reply("committed")

        out, err = io.StringIO(), io.StringIO()
        async with open_host(Settings(), model=FailsOnce()) as host:
            cli = Terminal(host, "local", out=out, err=err)
            await cli.interact(io.StringIO("one\ntwo\n/quit\n"))
        self.assertIn("execution_failed", err.getvalue())
        self.assertNotIn("private", err.getvalue())
        self.assertEqual(out.getvalue(), "preview\ncommitted\n")

    async def test_host_composes_shared_skills_and_owner_scoped_memory(self):
        settings = Settings.from_env({
            "AGENT_SKILLS_DIR": str(self.root / "skills"),
            "AGENT_MEMORY_DB": str(self.root / "memory.sqlite3"),
            "AGENT_MEMORY_WRITES": "true",
        })
        settings.skills_dir.mkdir()
        (settings.skills_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: Demo skill\n---\nbody", encoding="utf-8",
        )
        await MemoryStore(settings.memory_db).remember("a", "project", "private name")

        class Inspect:
            async def complete(self, messages, tools):
                self.tools = [t.name for t in tools]
                self.last = messages[-1]
                return Reply("; ".join(m.text for m in messages if isinstance(m, ContextNote)))

        model = Inspect()
        async with open_host(settings, model=model) as host:
            a, b = await asyncio.gather(*(
                host.chat.run(ChatRequest("project"), user_id=owner) for owner in ("a", "b")
            ))
        self.assertEqual(model.tools, ["load_skill", "memory_save", "memory_forget"])
        self.assertEqual(model.last, UserMessage("project"))
        self.assertIn("Demo skill", a.reply)
        self.assertIn("private name", a.reply)
        self.assertNotIn("private name", b.reply)

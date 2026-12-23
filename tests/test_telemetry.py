"""Telemetry is a best-effort observer, not a second persistence path."""
import asyncio
import json
from contextlib import aclosing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agent_runtime import (
    AgentRuntime,
    ChatRequest,
    Plugin,
    Reply,
    RunEnded,
    RunStarted,
    TextChunk,
    TextDelta,
    Tool,
    ToolCall,
    ToolPermission,
    ToolSpec,
    UserMessage,
)
from apps.shared import Settings, open_host
from plugins.telemetry import JsonlTelemetry


class TraceTests(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "traces" / "events.jsonl"
        self.settings = Settings(trace_file=self.path)

    def rows(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    async def test_correlates_attempts_but_drops_raw_text_arguments_metadata_and_identity(self):
        class Model:
            async def stream(self, messages, tools):
                if isinstance(messages[-1], UserMessage):
                    yield TextChunk("secret-draft")
                    yield ToolCall("secret-id", "secret-name", "secret-input")
                else:
                    yield Reply("secret-reply")

        tool = Tool(ToolSpec("secret-name", "secret-spec"), AsyncMock(return_value="secret-output"),
                    ToolPermission.REQUIRE_APPROVAL)
        async with open_host(self.settings, model=Model(), plugins=[Plugin("tools", (tool,))]) as h:
            pending = await h.chat.run(
                ChatRequest("secret-question", metadata={"key": "secret-key"}),
                user_id="secret-user",
            )
            final = await h.approve("secret-user", pending.resume_request())
        self.assertNotIn("secret", self.path.read_text(encoding="utf-8"))
        first, second = self.rows()
        self.assertEqual(first["request_id"], pending.request_id)
        self.assertEqual(second["request_id"], final.request_id)
        self.assertEqual(first["session_id"], final.session_id)
        self.assertEqual(first["run_id"], second["run_id"])
        self.assertEqual((first["status"], second["status"]), ("waiting_approval", "completed"))
        self.assertEqual(first["approvals"], 1)
        self.assertEqual(first["delta_chars"], len("secret-draft"))
        self.assertEqual(first["tool_calls"], 1)
        self.assertEqual(second["tool_results"], 1)
        self.assertEqual(second["reply_chars"], len("secret-reply"))
        self.assertGreaterEqual(first["first_delta_ms"], 0)
        self.assertGreaterEqual(second["duration_ms"], 0)
        self.assertGreater(first["estimated_input_tokens"], 0)
        self.assertEqual(h.telemetry.metrics["written"], 2)

    async def test_failed_and_cancelled_runs_have_one_terminal_record_each(self):
        class Model:
            async def stream(self, messages, tools):
                yield TextChunk("draft")
                raise RuntimeError("sensitive")

        async with open_host(self.settings, model=Model()) as host:
            with self.assertRaises(RuntimeError):
                await host.chat.run(ChatRequest("q"), user_id="a")
            async with aclosing(host.chat.stream(ChatRequest("close"), user_id="b")) as stream:
                async for event in stream:
                    if isinstance(event, TextDelta):
                        break
        self.assertEqual([row["status"] for row in self.rows()], ["failed", "cancelled"])
        self.assertNotIn("sensitive", self.path.read_text(encoding="utf-8"))

    async def test_storage_failure_is_isolated_and_does_not_change_reply(self):
        settings = Settings(trace_file=self.path.parent.parent)
        with self.assertLogs("plugins.telemetry", level="WARNING"):
            async with open_host(settings) as host:
                result = await host.chat.run(ChatRequest("ok"), user_id="a")
        self.assertEqual(result.reply, "[echo] ok")
        self.assertEqual(host.telemetry.metrics["write_errors"], 1)
        self.assertEqual(host.telemetry.metrics["completed"], 1)

    async def test_bounded_queue_counts_drops_and_drains_without_blocking_caller(self):
        async with JsonlTelemetry(self.path, capacity=1) as trace:
            observe = trace.plugin().on_event
            for i in range(5):  # The single event loop has not yielded to its writer yet.
                observe(RunStarted(str(i)))
                observe(RunEnded(str(i), "completed"))
            self.assertEqual(trace.metrics["dropped"], 4)
            self.assertEqual(trace.metrics["completed"], 5)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(trace.metrics["written"], 1)

    async def test_standalone_plugin_counts_concurrent_runs_independently(self):
        class Echo:
            async def complete(self, messages, tools):
                await asyncio.sleep(0)
                return Reply(messages[-1].text)

        async with (
            JsonlTelemetry(self.path) as trace,
            AgentRuntime(Echo(), plugins=[trace.plugin()]) as agent,
        ):
            await asyncio.gather(*(agent.run("a" * n) for n in range(1, 16)))
        rows = self.rows()
        self.assertEqual(len({r["run_id"] for r in rows}), 15)
        self.assertEqual(sorted(r["reply_chars"] for r in rows), list(range(1, 16)))
        self.assertTrue(all(r["request_id"] is None for r in rows))

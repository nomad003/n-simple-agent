"""Timeouts are host controls, not observer actions. Exercise real pulls and cleanup."""
import asyncio
import io
import json
import os
import sys
from contextlib import aclosing, redirect_stderr
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from agent_runtime import (
    ChatRequest,
    ChatResponse,
    Plugin,
    Reply,
    RunEnded,
    TextChunk,
    TextDelta,
    Tool,
    ToolCall,
    ToolPermission,
    ToolSpec,
    UserMessage,
)
from apps.cli.terminal import Terminal, _error, main
from apps.shared import ChatTimeout, Settings, open_host


class SlowReport:
    """Total > 0.2s but every pull makes progress well within 0.2s."""

    async def stream(self, messages, tools):
        for part in ("agent", "-", "chat", " completed"):
            await asyncio.sleep(0.065)
            yield TextChunk(part)
        yield Reply("agent-chat completed")


class TimeoutTests(IsolatedAsyncioTestCase):
    async def test_interactive_and_json_reports_survive_the_previous_deadline(self):
        output, errors, data = io.StringIO(), io.StringIO(), io.StringIO()
        async with open_host(Settings(timeout=0.2), model=SlowReport()) as host:
            terminal = Terminal(host, "me", out=output, err=errors)
            one_shot = Terminal(host, "other", out=data, err=errors)
            await asyncio.gather(
                terminal.interact(io.StringIO("report\n/quit\n")),
                one_shot.send("report", as_json=True),
            )
            self.assertEqual(output.getvalue(), "agent-chat completed\n")
            self.assertNotIn("error:", errors.getvalue())
            self.assertEqual(json.loads(data.getvalue())["reply"], "agent-chat completed")
            async with host.chat.sessions.open("me", terminal.session_id) as session:
                self.assertEqual(session.history, (
                    UserMessage("report"), Reply("agent-chat completed"),
                ))

    async def test_stall_closes_provider_on_timeout_separates_error_and_repl_recovers(self):
        closed = asyncio.Event()
        ended = []

        class Paused:
            async def stream(self, messages, tools):
                if messages[-1].text == "report":
                    try:
                        yield TextChunk("agent")
                        await asyncio.Event().wait()
                    finally:
                        closed.set()
                yield Reply("next reply")

        terminal_output = io.StringIO()
        plugin = Plugin("ends", setup=lambda ctx: ctx.on(RunEnded, ended.append))
        async with open_host(Settings(timeout=0.1), model=Paused(), plugins=[plugin]) as host:
            terminal = Terminal(host, "me", out=terminal_output, err=terminal_output)
            async with asyncio.timeout(3):
                await terminal.interact(io.StringIO("report\nnext\n/quit\n"))
            self.assertTrue(closed.is_set())
            output = terminal_output.getvalue()
            self.assertIn("agent\nerror: timeout", output)
            self.assertIn("--timeout", output)
            self.assertIn("next reply", output)
            self.assertEqual([e.status for e in ended], ["cancelled", "completed"])
            async with host.chat.sessions.open("me", terminal.session_id) as session:
                self.assertEqual(session.history, (UserMessage("next"), Reply("next reply")))

    async def test_explicit_turn_deadline_still_bounds_active_generation(self):
        out = io.StringIO()
        config = Settings(timeout=1, turn_timeout=0.15)
        async with open_host(config, model=SlowReport()) as host:
            terminal = Terminal(host, "me", out=out, err=io.StringIO())
            with self.assertRaises(ChatTimeout) as expired:
                await terminal.send("report")
            self.assertTrue(expired.exception.total)
            self.assertIn("--turn-timeout", _error(expired.exception))
            self.assertNotIn("completed", out.getvalue())
            async with host.chat.sessions.open("me", terminal.session_id) as session:
                self.assertEqual(session.history, ())

    async def test_approval_resume_also_refreshes_on_progress_without_repeating_the_tool(self):
        class Propose(SlowReport):
            async def stream(self, messages, tools):
                if isinstance(messages[-1], UserMessage):
                    yield ToolCall("c", "note", "one")
                    return
                async for event in super().stream(messages, tools):
                    yield event

        execute = AsyncMock(return_value="ok")
        tool = Tool(ToolSpec("note", "save"), execute, ToolPermission.REQUIRE_APPROVAL)
        async with open_host(
            Settings(timeout=0.2), model=Propose(), plugins=[Plugin("notes", (tool,))],
        ) as host:
            out = io.StringIO()
            cli = Terminal(host, "local", out=out, err=io.StringIO())
            await cli.interact(io.StringIO("save\n/approve\n/quit\n"))
            self.assertIsNone(cli.pending)
            self.assertEqual(out.getvalue(), "agent-chat completed\n")
        execute.assert_awaited_once_with("one")

    async def test_timers_never_cancel_caller_while_it_has_the_stream(self):
        async with (
            open_host(Settings(timeout=0.05)) as host,
            aclosing(host.chat.stream(ChatRequest("q"), user_id="a")) as events,
        ):
            await anext(events)
            await asyncio.sleep(0.1)
            self.assertIsInstance([e async for e in events][-1], ChatResponse)
        async with (
            open_host(Settings(turn_timeout=0.05)) as host,
            aclosing(host.chat.stream(ChatRequest("q"), user_id="a")) as events,
        ):
            async for event in events:
                if isinstance(event, ChatResponse):
                    await asyncio.sleep(0.1)  # No timeout reading EOF after a committed reply.
            self.assertEqual(event.reply, "[echo] q")

    async def test_expired_total_while_consumer_pauses_does_not_start_another_pull(self):
        model = AsyncMock(spec=["complete"])
        model.complete = AsyncMock(return_value=Reply("too late"))
        async with open_host(Settings(turn_timeout=0.05), model=model) as host:
            async with aclosing(host.chat.stream(ChatRequest("q"), user_id="a")) as events:
                started = await anext(events)
                await asyncio.sleep(0.1)
                with self.assertRaises(ChatTimeout) as expired:
                    await anext(events)
                self.assertTrue(expired.exception.total)
            async with host.chat.sessions.open("a", started.session_id) as session:
                self.assertEqual(session.turns[started.run_id].status, "cancelled")
            model.complete.assert_not_awaited()

    async def test_real_provider_error_and_external_cancellation_are_not_host_timeouts(self):
        error = TimeoutError("sensitive provider URL")
        waiting = asyncio.Event()

        class Model:
            async def stream(self, messages, tools):
                yield TextChunk("partial\n")
                if messages[-1].text == "fail":
                    raise error
                waiting.set()
                await asyncio.Event().wait()

        out = io.StringIO()
        async with open_host(Settings(timeout=1), model=Model()) as host:
            terminal = Terminal(host, "me", out=out, err=io.StringIO())
            with self.assertRaises(TimeoutError) as caught:
                await terminal.send("fail")
            self.assertIs(caught.exception, error)
            self.assertNotIn("sensitive", _error(error))
            task = asyncio.create_task(terminal.send("cancel"))
            await asyncio.wait_for(waiting.wait(), timeout=2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(out.getvalue(), "partial\npartial\n")
            async with host.chat.sessions.open("me", terminal.session_id) as session:
                self.assertEqual(session.history, ())

    async def test_stall_during_tool_run_releases_session_and_never_retries(self):
        closed = asyncio.Event()

        async def slow(text):
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        execute = AsyncMock(side_effect=slow)
        model = AsyncMock(spec=["complete"])
        model.complete = AsyncMock(return_value=ToolCall("c", "wait", "q"))
        tool = Tool(ToolSpec("wait", "wait"), execute)
        async with open_host(
            Settings(timeout=0.1), model=model, plugins=[Plugin("tools", (tool,))],
        ) as host:
            async with aclosing(host.chat.stream(ChatRequest("q"), user_id="u")) as events:
                start = await anext(events)
                with self.assertRaises(ChatTimeout) as expired:
                    async for item in events:
                        self.assertNotIsInstance(item, (ChatResponse, TextDelta))
            self.assertFalse(expired.exception.total)
            self.assertTrue(closed.is_set())
            async with host.chat.sessions.open("u", start.session_id) as session:
                self.assertIsNone(session.pending)
                self.assertEqual(session.turns[start.run_id].status, "cancelled")
        execute.assert_awaited_once_with("q")
        model.complete.assert_awaited_once()


class TimeoutConfigTests(TestCase):
    def test_timeouts_are_independent_positive_finite_seconds(self):
        self.assertIsNone(Settings.from_env({}).turn_timeout)
        self.assertEqual(Settings.from_env({"AGENT_TIMEOUT": "300", "AGENT_TURN_TIMEOUT": "900"}),
                         Settings(timeout=300, turn_timeout=900))
        for name in ("AGENT_TIMEOUT", "AGENT_TURN_TIMEOUT"):
            for bad in ("-1", "0", "nan", "inf"):
                with self.subTest(name=name, value=bad), self.assertRaises(ValueError):
                    Settings.from_env({name: bad})

    def test_command_line_precedence_and_rejection_before_opening_the_host(self):
        for flag in ("--timeout", "--idle-timeout"):
            args = ["agent-chat", "--offline", flag, "300", "--turn-timeout", "900", "hello"]
            with (
                patch.dict(os.environ, {"AGENT_TIMEOUT": "20", "AGENT_TURN_TIMEOUT": "50"},
                           clear=True),
                patch.object(sys, "argv", args), patch("apps.cli.terminal._run") as run,
            ):
                self.assertEqual(main(), 0)
                parsed = run.await_args.args[1]
                self.assertEqual((parsed.timeout, parsed.turn_timeout), (300, 900))
        for flag in ("--timeout", "--turn-timeout"):
            with (
                patch.object(sys, "argv", ["agent-chat", "--offline", flag, "0", "hello"]),
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_status,
            ):
                main()
            self.assertEqual(exit_status.exception.code, 2)

"""Streaming, failure and cancellation through the public API only."""
import asyncio
from contextlib import aclosing
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agent_runtime import (
    AgentRuntime,
    MessageAdded,
    ModelProtocolError,
    Plugin,
    Reply,
    RunEnded,
    RunStarted,
    StepLimitExceeded,
    TextChunk,
    TextDelta,
    Tool,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)


class Script:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []
        self.closed = 0

    async def stream(self, messages, tools):
        self.requests.append((messages, tools))
        try:
            for part in next(self.steps):
                if isinstance(part, Exception):
                    raise part
                yield part
        finally:
            self.closed += 1


class StreamingTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.events = []
        self.execute = AsyncMock(return_value="42")
        self.spec = ToolSpec("lookup", "Look up a value")
        self.call = ToolCall("c1", "lookup", "answer")
        self.plugin = Plugin("test", (Tool(self.spec, self.execute),), self.events.append)

    async def test_one_ordered_feed_for_subscriber_and_caller_across_steps(self):
        model = Script(
            [TextChunk("checking"), self.call],
            [TextChunk("四"), TextChunk("十二"), Reply("四十二")],
        )
        runtime = AgentRuntime(model, max_steps=2)
        events = [e async for e in runtime.stream("question", plugins=[self.plugin])]
        run_id = events[0].run_id
        history = (UserMessage("question"), self.call, ToolResult("c1", "42"))
        self.assertEqual(model.requests, [(history[:1], (self.spec,)), (history, ())])
        self.assertEqual(model.closed, 2)
        self.execute.assert_awaited_once_with("answer")
        self.assertEqual(events, [
            RunStarted(run_id),
            MessageAdded(run_id, history[0]),
            TextDelta(run_id, 1, "checking"),
            MessageAdded(run_id, self.call),
            MessageAdded(run_id, history[2]),
            TextDelta(run_id, 2, "四"),
            TextDelta(run_id, 2, "十二"),
            MessageAdded(run_id, Reply("四十二")),
            RunEnded(run_id, "completed"),
        ])
        self.assertEqual(events, self.events)
        self.assertTrue(all(a is b for a, b in zip(self.events, events, strict=True)))

    async def test_run_uses_native_stream_and_returns_only_the_final_answer(self):
        model = Script([TextChunk("draft"), self.call], [Reply("answer")])
        model.complete = AsyncMock(side_effect=AssertionError("second execution path"))
        runtime = AgentRuntime(model, plugins=[self.plugin])
        self.assertEqual(await runtime.run("q"), Reply("answer"))
        model.complete.assert_not_awaited()
        self.execute.assert_awaited_once()
        self.assertEqual(self.events[-1].status, "completed")

    async def test_complete_only_adapter_produces_messages_not_fake_deltas(self):
        class SingleResponse:
            async def complete(self, messages, tools):
                return Reply("done")

        runtime = AgentRuntime(SingleResponse())
        events = [e async for e in runtime.stream("q")]
        run_id = events[0].run_id
        self.assertEqual(events, [
            RunStarted(run_id), MessageAdded(run_id, UserMessage("q")),
            MessageAdded(run_id, Reply("done")), RunEnded(run_id, "completed"),
        ])

    async def test_pull_is_lazy_and_closing_during_preview_closes_model_now(self):
        advanced = False
        closed = False

        class SlowModel:
            async def stream(self, messages, tools):
                nonlocal advanced, closed
                try:
                    yield TextChunk("first")
                    advanced = True
                    yield Reply("later")
                finally:
                    closed = True

        runtime = AgentRuntime(SlowModel(), plugins=[self.plugin])
        async with aclosing(runtime.stream("q")) as stream:
            self.assertEqual(self.events, [])
            self.assertIsInstance(await anext(stream), RunStarted)
            self.assertIsInstance(await anext(stream), MessageAdded)
            self.assertIsInstance(await anext(stream), TextDelta)
            await asyncio.sleep(0)
            self.assertFalse(advanced)
        self.assertTrue(closed)
        self.assertFalse(advanced)
        self.assertEqual(self.events[-1], RunEnded(self.events[0].run_id, "cancelled"))
        self.assertEqual(len(self.events), 4)

    async def test_upstream_close_error_is_not_masked_by_an_illegal_yield(self):
        class BrokenClose:
            async def stream(self, messages, tools):
                try:
                    yield TextChunk("preview")
                finally:
                    raise OSError("close failed")

        stream = AgentRuntime(BrokenClose(), plugins=[self.plugin]).stream("q")
        await anext(stream)
        await anext(stream)
        self.assertIsInstance(await anext(stream), TextDelta)
        with self.assertRaisesRegex(OSError, "close failed"):
            await stream.aclose()
        self.assertEqual(self.events[-1], RunEnded(self.events[0].run_id, "cancelled"))
        self.assertEqual(len(self.events), 4)

    async def test_closing_on_tool_proposal_never_starts_it(self):
        model = Script([self.call])
        runtime = AgentRuntime(model, plugins=[self.plugin])
        async with aclosing(runtime.stream("q")) as stream:
            await anext(stream)
            await anext(stream)
            self.assertEqual((await anext(stream)).message, self.call)
            self.assertEqual(model.closed, 1)
        self.execute.assert_not_awaited()
        self.assertEqual(self.events[-1].status, "cancelled")

    async def test_closing_on_final_reply_does_not_cancel_completed_run(self):
        runtime = AgentRuntime(Script([Reply("done")]), plugins=[self.plugin])
        async with aclosing(runtime.stream("q")) as stream:
            async for event in stream:
                if isinstance(event, MessageAdded) and isinstance(event.message, Reply):
                    break
        self.assertEqual(self.events[-1], RunEnded(self.events[0].run_id, "completed"))
        self.assertEqual(len(self.events), 4)

    async def test_cancelling_a_pending_read_propagates_and_closes_model(self):
        entered = asyncio.Event()
        closed = asyncio.Event()

        class WaitingModel:
            async def stream(self, messages, tools):
                try:
                    yield TextChunk("started")
                    entered.set()
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        task = asyncio.create_task(AgentRuntime(WaitingModel(), plugins=[self.plugin]).run("q"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertEqual(self.events[-1], RunEnded(self.events[0].run_id, "cancelled"))
        self.assertEqual(len(self.events), 4)

    async def test_cancelling_during_tool_execution_stops_the_loop(self):
        entered = asyncio.Event()

        async def wait_for_result(argument):
            entered.set()
            await asyncio.Event().wait()

        self.execute.side_effect = wait_for_result
        model = Script([self.call], [Reply("must not be reached")])
        runtime = AgentRuntime(model, plugins=[self.plugin])
        task = asyncio.create_task(runtime.run("q"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(self.events[-2].message, self.call)
        self.assertEqual(self.events[-1], RunEnded(self.events[0].run_id, "cancelled"))

    async def test_malformed_stream_never_commits_an_action_or_calls_a_tool(self):
        for parts in (
            [], [TextChunk("preview")], [TextChunk("")], ["raw"], [Reply("  ")],
            [self.call, self.call], [self.call, Reply("invalid")],
            [self.call, TextChunk("late")], [Reply("first"), Reply("second")],
            [ToolCall("", "lookup", "x")], [ToolCall("c2", "lookup", {})],
        ):
            with self.subTest(parts=parts):
                self.events.clear()
                model = Script(parts)
                with self.assertRaises(ModelProtocolError):
                    await AgentRuntime(model, plugins=[self.plugin]).run("q")
                self.assertEqual(model.closed, 1)
                self.assertEqual(self.events[-1].status, "failed")
                self.assertEqual(
                    [e.message for e in self.events if isinstance(e, MessageAdded)],
                    [UserMessage("q")],
                )
        self.execute.assert_not_awaited()

    async def test_transport_failure_after_action_prevents_commit_and_is_reraised(self):
        error = ConnectionError("private details")
        model = Script([TextChunk("preview"), self.call, error])
        events = []
        with self.assertRaises(ConnectionError) as caught:
            async for event in AgentRuntime(model, plugins=[self.plugin]).stream("q"):
                events.append(event)
        self.assertIs(caught.exception, error)
        self.assertEqual(events, self.events)
        self.assertEqual(events[-1], RunEnded(events[0].run_id, "failed", "ConnectionError"))
        self.assertEqual(len(events), 4)
        self.execute.assert_not_awaited()

    async def test_native_stream_respects_tool_budget_and_duplicate_checks(self):
        model = Script([self.call], [self.call])
        with self.assertRaisesRegex(ValueError, "duplicate tool call"):
            await AgentRuntime(model, plugins=[self.plugin]).run("q")
        self.execute.assert_awaited_once()
        with self.assertRaises(StepLimitExceeded):
            await AgentRuntime(Script([self.call]), max_steps=1, plugins=[self.plugin]).run("q")
        self.execute.assert_awaited_once()

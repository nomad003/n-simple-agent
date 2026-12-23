"""Black-box tests: only the same public API as a host or plugin would use."""
import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agent_runtime import (
    AgentRuntime,
    MessageAdded,
    Plugin,
    Reply,
    RunEnded,
    RunStarted,
    StepLimitExceeded,
    Tool,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)


class ScriptedModel:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.requests = []

    async def complete(self, messages, tools):
        self.requests.append((messages, tools))
        return next(self.actions)


class RuntimeTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.events = []
        self.recorder = Plugin("recorder", on_event=self.events.append)
        self.execute = AsyncMock(return_value="42")
        self.spec = ToolSpec("lookup", "Look up a value")
        self.lookup = Plugin("lookup", tools=(Tool(self.spec, self.execute),))
        self.call = ToolCall("c1", "lookup", "answer")

    async def test_direct_reply_needs_no_plugins_or_shared_history(self):
        model = ScriptedModel(Reply("first"), Reply("second"))
        runtime = AgentRuntime(model)
        self.assertEqual(await runtime.run("one"), Reply("first"))
        self.assertEqual(await runtime.run("two"), Reply("second"))
        self.assertEqual(model.requests, [((UserMessage("one"),), ()), ((UserMessage("two"),), ())])

    async def test_tool_result_goes_back_to_model_and_events_follow_history(self):
        model = ScriptedModel(self.call, Reply("done"))
        runtime = AgentRuntime(model, plugins=[self.recorder], max_steps=2)
        result = await runtime.run("question", plugins=[self.lookup])
        self.execute.assert_awaited_once_with("answer")
        history = (UserMessage("question"), self.call, ToolResult("c1", "42"))
        self.assertEqual(model.requests, [(history[:1], (self.spec,)), (history, ())])
        run_id = self.events[0].run_id
        self.assertEqual(self.events, [
            RunStarted(run_id),
            *(MessageAdded(run_id, msg) for msg in (*history, Reply("done"))),
            RunEnded(run_id, "completed"),
        ])
        self.assertEqual(result, Reply("done"))

    async def test_scopes_do_not_leak_between_overlapping_runs(self):
        entered, resume = asyncio.Event(), asyncio.Event()

        class OverlapModel:
            async def complete(self, messages, tools):
                if messages[0].text == "private":
                    entered.set()
                    await resume.wait()
                return Reply(",".join(tool.name for tool in tools) or "none")

        runtime = AgentRuntime(OverlapModel())
        private = asyncio.create_task(runtime.run("private", plugins=[self.lookup, self.recorder]))
        await asyncio.wait_for(entered.wait(), timeout=2)
        try:
            self.assertEqual(await runtime.run("public"), Reply("none"))
        finally:
            resume.set()
        self.assertEqual(await private, Reply("lookup"))
        self.assertEqual(len({event.run_id for event in self.events}), 1)
        self.assertEqual(await runtime.run("later"), Reply("none"))
        self.assertEqual(len(self.events), 4)

    async def test_conflicts_fail_before_start_without_changing_inventory(self):
        model = ScriptedModel(Reply("ok"))
        runtime = AgentRuntime(model, plugins=[self.recorder, self.lookup])
        with self.assertRaisesRegex(ValueError, "duplicate plugin"):
            await runtime.run("bad", plugins=[Plugin("recorder")])
        with self.assertRaisesRegex(ValueError, "duplicate tool"):
            await runtime.run("bad", plugins=[Plugin("other", tools=self.lookup.tools)])
        self.assertEqual(model.requests, [])
        self.assertEqual(self.events, [])
        self.assertEqual(await runtime.run("ok"), Reply("ok"))

    async def test_faulty_observer_does_not_override_success_or_skip_other_listeners(self):
        def broken(event):
            raise RuntimeError("trace unavailable")

        runtime = AgentRuntime(ScriptedModel(Reply("ok")), plugins=[Plugin("bad", on_event=broken)])
        with self.assertLogs(level="ERROR") as logs:
            self.assertEqual(await runtime.run("hello", plugins=[self.recorder]), Reply("ok"))
        self.assertEqual(len(logs.records), 4)
        self.assertEqual(len(self.events), 4)
        self.assertEqual(self.events[-1].status, "completed")

    async def test_unknown_or_duplicate_call_never_executes(self):
        runtime = AgentRuntime(ScriptedModel(ToolCall("bad", "other", ""), self.call, self.call),
                               plugins=[self.lookup])
        with self.assertRaisesRegex(ValueError, "unknown tool"):
            await runtime.run("unknown")
        self.execute.assert_not_awaited()
        with self.assertRaisesRegex(ValueError, "duplicate tool call"):
            await runtime.run("duplicate")
        self.execute.assert_awaited_once()

    async def test_limit_rejects_final_step_tool_before_side_effect(self):
        model = ScriptedModel(self.call)
        runtime = AgentRuntime(model, plugins=[self.lookup, self.recorder], max_steps=1)
        with self.assertRaises(StepLimitExceeded):
            await runtime.run("q")
        self.assertEqual(model.requests[0][1], ())
        self.execute.assert_not_awaited()
        self.assertEqual(self.events[-1], RunEnded(self.events[0].run_id, "failed", "StepLimitExceeded"))

    async def test_tool_failure_propagates_once_and_ends_run(self):
        err = RuntimeError("private detail")
        self.execute.side_effect = err
        runtime = AgentRuntime(ScriptedModel(self.call), plugins=[self.lookup, self.recorder])
        with self.assertRaises(RuntimeError) as caught:
            await runtime.run("q")
        self.assertIs(caught.exception, err)
        self.execute.assert_awaited_once()
        self.assertEqual(self.events[-1], RunEnded(self.events[0].run_id, "failed", "RuntimeError"))
        self.assertEqual(sum(isinstance(e, RunEnded) for e in self.events), 1)

    async def test_real_cancellation_is_not_a_failure_or_a_reply(self):
        entered = asyncio.Event()

        class WaitingModel:
            async def complete(self, messages, tools):
                entered.set()
                await asyncio.Event().wait()

        runtime = AgentRuntime(WaitingModel(), plugins=[self.recorder])
        task = asyncio.create_task(runtime.run("wait"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.events[-1], RunEnded(self.events[0].run_id, "cancelled"))
        self.assertEqual(len(self.events), 3)

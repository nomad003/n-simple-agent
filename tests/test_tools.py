"""Black-box tests for scoped tool discovery, validation and host approval."""
import asyncio
from contextlib import aclosing
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock

from agent_runtime import (
    AgentRuntime,
    MessageAdded,
    ModelProtocolError,
    Plugin,
    Reply,
    RunEnded,
    StepLimitExceeded,
    Tool,
    ToolApprovalRequested,
    ToolApprovalRequired,
    ToolCall,
    ToolDenied,
    ToolPermission,
    ToolResult,
    ToolSpec,
    UserMessage,
)


def parameters():
    return {
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 1, "maximum": 3},
            "items": {
                "type": "array", "minItems": 1, "maxItems": 2,
                "items": {
                    "type": "object",
                    "properties": {"label": {"type": "string", "minLength": 1, "maxLength": 6}},
                    "required": ["label"],
                },
            },
            "mode": {"type": "string", "enum": ["a", "b"]},
            "dry_run": {"type": "boolean"},
        },
        "required": ["count", "items"],
    }


def arguments():
    return {"count": 2, "items": [{"label": "文本"}], "mode": "a"}


class ToolSchemaTests(TestCase):
    def test_spec_is_detached_and_closed_recursively(self):
        original = parameters()
        spec = ToolSpec("note", "create notes", original)
        original["properties"]["count"]["minimum"] = -1
        exported = spec.json_schema()
        exported["required"].clear()
        self.assertEqual(spec.json_schema()["required"], ["count", "items"])
        self.assertFalse(exported["additionalProperties"])
        self.assertFalse(exported["properties"]["items"]["items"]["additionalProperties"])
        with self.assertRaises(TypeError):
            spec.parameters["properties"]["count"]["minimum"] = -1
        with self.assertRaisesRegex(ValueError, "note.count"):
            spec.validate({**arguments(), "count": 0})

    def test_malformed_or_unsupported_schemas_fail_at_definition(self):
        for schema in (
            {"type": "string"},
            {"type": "object", "additionalProperties": True},
            {"type": "object", "required": ["missing"]},
            {"type": "object", "properties": {"x": {"type": "array"}}},
            {"type": "object", "properties": {"x": {"type": "string", "pattern": "x"}}},
            {"type": "object", "properties": {"x": {"type": "integer", "enum": [True]}}},
            {"type": "object", "properties": {"x": {"type": "number", "minimum": 2, "maximum": 1}}},
        ):
            with self.subTest(schema=schema), self.assertRaises((TypeError, ValueError)):
                ToolSpec("invalid", "", parameters=schema)

    def test_bad_json_values_cannot_enter_a_call(self):
        for value in (float("inf"), float("nan"), object(), {1: "non-string key"}):
            with self.subTest(value=value), self.assertRaises(ModelProtocolError):
                ToolCall("id", "note", arguments={"nested": [value]})

    def test_text_api_normalizes_to_the_wire_shape(self):
        call = ToolCall("id", "lookup", argument="abc")
        self.assertEqual(call, ToolCall("id", "lookup", arguments={"argument": "abc"}))
        self.assertEqual(call.argument, "abc")
        self.assertEqual(call.arguments_dict(), {"argument": "abc"})
        with self.assertRaises(TypeError):
            ToolCall("id", "lookup", argument="x", arguments={"argument": "y"})


class Propose:
    def __init__(self, call):
        self.call = call
        self.requests = []

    async def complete(self, messages, tools):
        self.requests.append((messages, tools))
        return self.call if len(messages) == 1 else Reply("done")


class ToolExecutionTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.events = []
        self.spec = ToolSpec("note", "create notes", parameters())
        self.execute = AsyncMock(return_value="saved")
        self.call = ToolCall("id", "note", arguments=arguments())
        self.model = Propose(self.call)

    def runtime(self, permission=ToolPermission.ALLOW, *, approve=None, **options):
        tool = Tool(self.spec, self.execute, permission=permission)
        return AgentRuntime(
            self.model, plugins=[Plugin("notes", (tool,), self.events.append)],
            approve_tool=approve, **options,
        )

    async def test_inventory_is_scoped_no_executor_or_static_denials_are_exposed(self):
        runtime = self.runtime(ToolPermission.DENY)
        extra = ToolSpec("lookup", "read")
        local = Plugin("local", (Tool(extra, self.execute),))
        self.assertEqual(runtime.tool_specs(plugins=[local]), (extra,))
        self.assertEqual(runtime.tool_specs(), ())
        self.assertFalse(hasattr(extra, "execute"))
        allow = Plugin("allow", tool_policy=lambda _: ToolPermission.ALLOW)
        with self.assertRaises(ToolDenied):
            await runtime.run("q", plugins=[allow])
        self.assertEqual(self.model.requests[0][1], ())
        self.execute.assert_not_awaited()

    async def test_text_tools_cannot_skip_scoped_permissions(self):
        call = ToolCall("id", "echo", "old interface")
        spec = ToolSpec("echo", "legacy text")
        tool = Tool(spec, self.execute)
        policy = Mock(return_value=ToolPermission.REQUIRE_APPROVAL)
        runtime = AgentRuntime(Propose(call), plugins=[Plugin("legacy", (tool,))])
        with self.assertRaises(ToolApprovalRequired):
            await runtime.run("q", plugins=[Plugin("ask", tool_policy=policy)])
        policy.assert_called_once_with(call)
        self.execute.assert_not_awaited()
        self.assertEqual(await runtime.run("q"), Reply("done"))
        self.execute.assert_awaited_once_with("old interface")

    async def test_replayed_id_is_rejected_before_a_second_approval(self):
        class RepeatingModel:
            async def complete(self, messages, tools):
                return ToolCall("same-id", "ping", arguments={})

        approve = AsyncMock(return_value=True)
        spec = ToolSpec("ping", "no arguments", parameters={"type": "object"})
        tool = Tool(spec, self.execute, ToolPermission.REQUIRE_APPROVAL)
        runtime = AgentRuntime(
            RepeatingModel(), plugins=[Plugin("ping", (tool,))], approve_tool=approve,
        )
        with self.assertRaisesRegex(ValueError, "duplicate tool call id"):
            await runtime.run("q")
        approve.assert_awaited_once()
        self.execute.assert_awaited_once_with({})

    async def test_validation_precedes_observation_policy_and_approval(self):
        policy = Mock(return_value=ToolPermission.ALLOW)
        approve = AsyncMock(return_value=True)
        runtime = self.runtime(ToolPermission.REQUIRE_APPROVAL, approve=approve)
        for invalid in (
            {}, {**arguments(), "dry_run": 1}, {**arguments(), "approved": True},
            {**arguments(), "count": True}, {**arguments(), "count": "1"},
            {**arguments(), "count": 4}, {**arguments(), "mode": "unknown"},
            {**arguments(), "items": []}, {**arguments(), "items": [{"label": ""}]},
            {**arguments(), "items": [{"label": "ok", "unexpected": 1}]},
        ):
            with self.subTest(invalid=invalid):
                self.model.call = ToolCall("bad", "note", arguments=invalid)
                with self.assertRaises(ModelProtocolError):
                    await runtime.run("q", plugins=[Plugin("filter", tool_policy=policy)])
                self.assertEqual(self.events[-1].status, "failed")
        self.assertFalse(any(isinstance(e, ToolApprovalRequested) for e in self.events))
        self.assertTrue(all(
            isinstance(e.message, UserMessage) for e in self.events if isinstance(e, MessageAdded)
        ))
        policy.assert_not_called()
        approve.assert_not_awaited()
        self.execute.assert_not_awaited()

    async def test_approval_is_bound_to_frozen_call_and_not_added_to_history(self):
        source = arguments()
        call = self.model.call = ToolCall("id", "note", arguments=source)
        source["items"][0]["label"] = "changed"
        requests = []

        async def approve(request):
            requests.append(request)
            self.assertIs(self.events[-1], request)
            self.execute.assert_not_awaited()
            with self.assertRaises(TypeError):
                request.call.arguments["items"][0]["label"] = "changed"
            request.call.arguments_dict()["items"].clear()
            return True

        runtime = self.runtime(ToolPermission.REQUIRE_APPROVAL, approve=approve)
        local = Plugin("cannot-downgrade", tool_policy=lambda _: ToolPermission.ALLOW)
        stream = [e async for e in runtime.stream("q", plugins=[local])]
        run_id = self.events[0].run_id
        self.assertEqual(stream, self.events)
        self.assertEqual(requests, [ToolApprovalRequested(run_id, call)])
        self.assertIs(requests[0].call, call)
        self.assertEqual(call.arguments_dict(), arguments())
        self.assertEqual(self.execute.await_count, 1)
        self.assertIs(self.execute.await_args.args[0], call.arguments)
        self.assertEqual(self.model.requests[1][0], (
            UserMessage("q"), call, ToolResult("id", "saved"),
        ))
        self.assertEqual(stream[-1], RunEnded(run_id, "completed"))

    async def test_no_host_approval_cannot_be_replaced_by_an_observer(self):
        observer = Plugin("not-an-approver", on_event=lambda _: True)
        runtime = self.runtime(ToolPermission.REQUIRE_APPROVAL)
        with self.assertRaises(ToolApprovalRequired):
            await runtime.run("q", plugins=[observer])
        self.assertIsInstance(self.events[-2], ToolApprovalRequested)
        self.assertEqual(self.events[-1].error_type, "ToolApprovalRequired")
        self.execute.assert_not_awaited()

    async def test_only_literal_true_approves_and_decisions_are_not_cached(self):
        approve = Mock(side_effect=[False, None, "yes", 1, True, False])
        runtime = self.runtime(ToolPermission.REQUIRE_APPROVAL, approve=approve)
        for _ in range(4):
            with self.assertRaises(ToolDenied):
                await runtime.run("q")
        self.execute.assert_not_awaited()
        self.assertEqual(await runtime.run("q"), Reply("done"))
        with self.assertRaises(ToolDenied):
            await runtime.run("q")
        self.execute.assert_awaited_once()
        self.assertEqual(len({c.args[0].run_id for c in approve.call_args_list}), 6)

    async def test_deny_beats_approval_in_either_order(self):
        approve = AsyncMock(return_value=True)
        ask = Plugin("ask", tool_policy=AsyncMock(return_value=ToolPermission.REQUIRE_APPROVAL))
        deny = Plugin("deny", tool_policy=lambda _: ToolPermission.DENY)
        runtime = self.runtime(approve=approve)
        for policies in ([ask, deny], [deny, ask]):
            with self.assertRaises(ToolDenied):
                await runtime.run("q", plugins=policies)
        self.assertFalse(any(isinstance(e, ToolApprovalRequested) for e in self.events))
        approve.assert_not_awaited()
        self.execute.assert_not_awaited()

    async def test_invalid_policy_or_callback_failure_fails_closed(self):
        approve = AsyncMock(side_effect=TimeoutError("no decision"))
        runtime = self.runtime(ToolPermission.REQUIRE_APPROVAL, approve=approve)
        with self.assertRaises(TypeError):
            await runtime.run("q", plugins=[Plugin("bad", tool_policy=lambda _: "allow")])
        with self.assertRaisesRegex(RuntimeError, "policy down"):
            await runtime.run("q", plugins=[
                Plugin("bad", tool_policy=Mock(side_effect=RuntimeError("policy down"))),
            ])
        approve.assert_not_awaited()
        with self.assertRaises(TimeoutError):
            await runtime.run("q")
        self.assertEqual(len(self.model.requests), 3)
        self.execute.assert_not_awaited()

    async def test_closing_on_approval_does_not_start_the_callback(self):
        approve = AsyncMock(return_value=True)
        runtime = self.runtime(ToolPermission.REQUIRE_APPROVAL, approve=approve)
        async with aclosing(runtime.stream("q")) as stream:
            async for event in stream:
                if isinstance(event, ToolApprovalRequested):
                    break
        self.assertEqual(self.events[-1].status, "cancelled")
        approve.assert_not_awaited()
        self.execute.assert_not_awaited()

    async def test_cancelled_approval_cannot_start_execution_even_if_host_swallows_cancel(self):
        entered = asyncio.Event()

        async def approve(request):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return True

        runtime = self.runtime(ToolPermission.REQUIRE_APPROVAL, approve=approve)
        task = asyncio.create_task(runtime.run("q"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.events[-1].status, "cancelled")
        self.execute.assert_not_awaited()

    async def test_policy_scope_does_not_leak_during_overlapping_approvals(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def approve(request):
            entered.set()
            await release.wait()
            return False

        runtime = self.runtime(approve=approve)
        ask = Plugin("ask", tool_policy=lambda _: ToolPermission.REQUIRE_APPROVAL)
        private = asyncio.create_task(runtime.run("private", plugins=[ask]))
        await asyncio.wait_for(entered.wait(), timeout=2)
        try:
            self.assertEqual(await asyncio.wait_for(runtime.run("normal"), 2), Reply("done"))
        finally:
            release.set()
        with self.assertRaises(ToolDenied):
            await private
        self.execute.assert_awaited_once()

    async def test_step_limit_checked_before_policies_or_approval(self):
        policy = Mock(return_value=ToolPermission.REQUIRE_APPROVAL)
        approve = Mock(return_value=True)
        runtime = self.runtime(approve=approve, max_steps=1)
        with self.assertRaises(StepLimitExceeded):
            await runtime.run("no budget", plugins=[Plugin("p", tool_policy=policy)])
        policy.assert_not_called()
        approve.assert_not_called()
        self.execute.assert_not_awaited()

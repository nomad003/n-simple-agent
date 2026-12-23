"""Public plugin lifetimes, delivery order and controlled model extensions."""
import asyncio
from contextlib import aclosing
from dataclasses import FrozenInstanceError
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agent_runtime import (
    AgentRuntime,
    MessageAdded,
    Plugin,
    Reply,
    RunEnded,
    RunStarted,
    SystemMessage,
    TextChunk,
    TextDelta,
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


class Model:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.requests = []

    async def complete(self, messages, tools):
        self.requests.append((messages, tools))
        return next(self.outputs, Reply("ok"))


def resource(name, log, *, fail=False):
    async def setup(ctx):
        log.append(f"+{name}")
        ctx.on_close(lambda: log.append(f"-{name}"))
        if fail:
            raise RuntimeError(f"setup failed: {name}")
        ctx.on(RunEnded, lambda e: log.append(f"{name}:{e.status}"))

    return Plugin(name, setup=setup)


class PluginLifetimeTests(IsolatedAsyncioTestCase):
    async def test_root_mount_and_run_scopes_open_once_and_release_in_reverse_order(self):
        log = []
        runtime = AgentRuntime(Model(), plugins=[resource("root", log)])
        local = resource("local", log)
        self.assertEqual(runtime.tool_specs(plugins=[local]), ())
        self.assertEqual(log, [])
        async with runtime:
            self.assertEqual(log, ["+root"])
            async with runtime.mount(resource("mounted", log)):
                await runtime.run("first", plugins=[local])
                await runtime.run("second", plugins=[local])
            await runtime.run("third")
        await runtime.aclose()
        self.assertEqual(log, [
            "+root", "+mounted",
            "+local", "root:completed", "mounted:completed", "local:completed", "-local",
            "+local", "root:completed", "mounted:completed", "local:completed", "-local",
            "-mounted", "root:completed", "-root",
        ])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            await runtime.run("late")
        with self.assertRaisesRegex(RuntimeError, "closed"):
            async with runtime.mount(local):
                self.fail("cannot reactivate a closed host")

    async def test_cleanup_is_complete_when_the_caller_receives_run_ended(self):
        log = []

        def setup(ctx):
            async def finish():
                await asyncio.sleep(0)
                log.append("second")

            ctx.on_close(lambda: log.append("first"))
            ctx.on_close(finish)
            ctx.on(RunEnded, lambda e: log.append(e.status))

        stream = AgentRuntime(Model()).stream("hello", plugins=[Plugin("p", setup=setup)])
        async with aclosing(stream):
            async for event in stream:
                if isinstance(event, RunEnded):
                    self.assertEqual(log, ["completed", "second", "first"])
                    break
        self.assertEqual(log, ["completed", "second", "first"])

    async def test_conflicts_are_rejected_before_setup_and_discovery_has_no_effects(self):
        log = []
        tool = Tool(ToolSpec("lookup", "read"), AsyncMock(return_value="found"))
        plugin = Plugin("catalog", (tool,), setup=lambda ctx: log.append("setup"))
        runtime = AgentRuntime(Model(), plugins=[plugin])
        self.assertEqual(runtime.tool_specs(), (tool.spec,))
        with self.assertRaisesRegex(ValueError, "duplicate tool"):
            await runtime.run("q", plugins=[Plugin("other", (tool,))])
        with self.assertRaisesRegex(ValueError, "duplicate plugin"):
            async with runtime.mount(plugin):
                self.fail("duplicate plugin was mounted")
        await runtime.aclose()
        self.assertEqual(log, [])

    async def test_failed_setup_unwinds_even_partial_registration_and_keeps_host_usable(self):
        log = []
        model = Model()
        async with AgentRuntime(model, plugins=[resource("root", log)]) as runtime:
            with self.assertRaisesRegex(RuntimeError, "setup failed: second"):
                await runtime.run("q", plugins=[
                    resource("first", log), resource("second", log, fail=True),
                ])
            self.assertEqual(log, ["+root", "+first", "+second", "-second", "-first"])
            with self.assertRaisesRegex(RuntimeError, "setup failed: bad"):
                async with runtime.mount(resource("bad", log, fail=True)):
                    self.fail("broken mount became visible")
            self.assertEqual(model.requests, [])
            self.assertEqual(await runtime.run("ok"), Reply("ok"))
        self.assertEqual(log[-4:], ["+bad", "-bad", "root:completed", "-root"])

    async def test_failed_initial_start_rolls_back_then_can_retry(self):
        log = []

        def once(ctx):
            ctx.on_close(lambda: log.append("-once"))
            if not log.count("-once"):
                raise ValueError("warming up")

        runtime = AgentRuntime(Model(), plugins=[resource("first", log), Plugin("p", setup=once)])
        with self.assertRaisesRegex(ValueError, "warming up"):
            await runtime.run("bad")
        self.assertEqual(log, ["+first", "-once", "-first"])
        async with runtime:
            await runtime.run("q")
        self.assertEqual(log[-4:], ["+first", "first:completed", "-once", "-first"])

    async def test_lazy_setup_only_runs_once_across_simultaneous_first_requests(self):
        entered, ready = asyncio.Event(), asyncio.Event()
        activations = []

        async def start(ctx):
            activations.append(ctx.run_id)
            entered.set()
            await ready.wait()

        runtime = AgentRuntime(Model(), plugins=[Plugin("shared", setup=start)])
        first = asyncio.create_task(runtime.run("a"))
        await asyncio.wait_for(entered.wait(), 2)
        second = asyncio.create_task(runtime.run("b"))
        await asyncio.sleep(0)
        self.assertFalse(second.done())
        ready.set()
        await asyncio.gather(first, second)
        await runtime.aclose()
        self.assertEqual(activations, [None])

    async def test_reentrant_startup_fails_without_deadlock_and_unwinds(self):
        log = []

        async def setup(ctx):
            ctx.on_close(lambda: log.append("closed"))
            await asyncio.create_task(runtime.run("nested"))

        runtime = AgentRuntime(Model(), plugins=[Plugin("nested", setup=setup)])
        with self.assertRaisesRegex(RuntimeError, "re-enter"):
            await asyncio.wait_for(runtime.run("outer"), 2)
        self.assertEqual(log, ["closed"])

    async def test_mount_not_visible_until_setup_succeeds_and_does_not_block_other_runs(self):
        entered, resume = asyncio.Event(), asyncio.Event()
        log = []

        async def setup(ctx):
            ctx.on_close(lambda: log.append("closed"))
            ctx.on(RunStarted, lambda event: log.append("started"))
            entered.set()
            await resume.wait()

        tool = Tool(ToolSpec("temp", "temporary"), AsyncMock(return_value="ok"))
        plugin = Plugin("temp", (tool,), setup=setup)
        runtime = AgentRuntime(Model())

        async def use_plugin():
            async with runtime.mount(plugin):
                self.assertEqual(runtime.tool_specs(), (tool.spec,))
                await runtime.run("after")

        mounting = asyncio.create_task(use_plugin())
        await asyncio.wait_for(entered.wait(), 2)
        try:
            self.assertEqual(runtime.tool_specs(), ())
            await asyncio.wait_for(runtime.run("during"), 2)
            with self.assertRaisesRegex(ValueError, "duplicate tool"):
                async with runtime.mount(Plugin("conflict", (tool,))):
                    self.fail("name not reserved")
            self.assertEqual(log, [])
        finally:
            resume.set()
            await mounting
        self.assertEqual(log, ["started", "closed"])
        self.assertEqual(runtime.tool_specs(), ())

    async def test_cancelled_mount_is_not_published_even_if_setup_catches_cancellation(self):
        started = asyncio.Event()
        log = []

        async def setup(ctx):
            ctx.on_close(lambda: log.append("released"))
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return

        runtime = AgentRuntime(Model())

        async def use_plugin():
            async with runtime.mount(Plugin("temp", setup=setup)):
                self.fail("cancelled mount became visible")

        task = asyncio.create_task(use_plugin())
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(log, ["released"])
        async with runtime.mount(Plugin("temp")):
            self.assertEqual(await runtime.run("retry"), Reply("ok"))
        await runtime.aclose()

    async def test_runtime_close_inside_a_mount_does_not_dispose_twice(self):
        log = []
        runtime = AgentRuntime(Model(), plugins=[resource("root", log)])
        async with runtime.mount(resource("temp", log)):
            await runtime.aclose()
        self.assertEqual(log, ["+root", "+temp", "-temp", "-root"])

    async def test_unmount_and_close_keep_pinned_bindings_until_last_stream_exits(self):
        log = []
        tool = Tool(ToolSpec("read", "lookup"), AsyncMock(return_value="done"))
        plugin = Plugin("temp", (tool,), setup=resource("temp", log).setup)
        runtime = AgentRuntime(Model(), plugins=[resource("root", log)])
        async with runtime.mount(plugin):
            self.assertEqual(runtime.tool_specs(), (tool.spec,))
            first, second = runtime.stream("a"), runtime.stream("b")
            await anext(first)
            await anext(second)
        self.assertEqual(runtime.tool_specs(), ())
        await runtime.aclose()
        self.assertEqual(log, ["+root", "+temp"])
        await first.aclose()
        self.assertEqual(log[-2:], ["root:cancelled", "temp:cancelled"])
        self.assertEqual([e async for e in second][-1].status, "completed")
        self.assertEqual(log[-4:], ["root:completed", "temp:completed", "-temp", "-root"])

    async def test_run_setup_isolated_even_for_the_same_plugin_instance(self):
        seen = {}
        waiting = asyncio.Event()

        async def setup(ctx):
            seen[ctx.run_id] = []
            ctx.on(RunStarted, lambda e: seen[ctx.run_id].append(e.run_id))
            ctx.on_close(lambda: seen[ctx.run_id].append("closed"))
            if len(seen) == 2:
                waiting.set()
            await waiting.wait()

        plugin = Plugin("per-run", setup=setup)
        runtime = AgentRuntime(Model())
        await asyncio.wait_for(asyncio.gather(
            runtime.run("one", plugins=[plugin]), runtime.run("two", plugins=[plugin]),
        ), 2)
        self.assertEqual(len(seen), 2)
        for run_id, values in seen.items():
            self.assertIsNotNone(run_id)
            self.assertEqual(values, [run_id, "closed"])

    async def test_cancellation_during_setup_releases_resources_without_starting_run(self):
        entered = asyncio.Event()
        log = []

        async def setup(ctx):
            ctx.on_close(lambda: log.append("closed"))
            entered.set()
            await asyncio.Event().wait()

        runtime = AgentRuntime(Model())
        plugin = Plugin("pending", on_event=log.append, setup=setup)
        task = asyncio.create_task(runtime.run("q", plugins=[plugin]))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(log, ["closed"])
        self.assertEqual(await runtime.run("another"), Reply("ok"))

    async def test_closing_preview_closes_provider_before_plugin_resource(self):
        log = []

        class Streaming:
            async def stream(self, messages, tools):
                try:
                    yield TextChunk("preview")
                    yield Reply("ok")
                finally:
                    log.append("provider closed")

        runtime = AgentRuntime(Streaming())
        async with aclosing(runtime.stream("q", plugins=[resource("p", log)])) as stream:
            async for event in stream:
                if isinstance(event, TextDelta):
                    break
        self.assertEqual(log, ["+p", "p:cancelled", "provider closed", "-p"])


class PluginHookTests(IsolatedAsyncioTestCase):
    async def test_subscription_order_filters_and_listener_failures_are_isolated(self):
        log = []
        contexts = []

        def fail(event):
            raise RuntimeError("display failed")

        def setup(ctx):
            contexts.append(ctx)
            ctx.on(RunStarted, fail)
            ctx.on(RunStarted, lambda event: log.append("start"))
            ctx.on(MessageAdded, lambda event: log.append(event.message))
            ctx.on(RunEnded, lambda event: log.append(event.status))

        runtime = AgentRuntime(Model(), plugins=[Plugin("events", setup=setup)])
        with self.assertLogs(level="ERROR") as errors:
            self.assertEqual(await runtime.run("q"), Reply("ok"))
        self.assertEqual(log, ["start", UserMessage("q"), Reply("ok"), "completed"])
        self.assertEqual(len(errors.records), 1)
        ctx = contexts[0]
        with self.assertRaises(RuntimeError):
            ctx.on(RunEnded, log.append)
        with self.assertRaises(RuntimeError):
            ctx.on_close(lambda: None)
        with self.assertRaises(RuntimeError):
            ctx.before_model(lambda _: None)
        await runtime.aclose()

    async def test_bad_subscriptions_do_not_start_a_run(self):
        model = Model()
        for event_type, callback in ((str, print), (RunEnded, AsyncMock()), (RunEnded, None)):
            def setup(ctx, kind=event_type, handler=callback):
                ctx.on(kind, handler)

            with self.assertRaises(TypeError):
                await AgentRuntime(model).run("q", plugins=[Plugin("bad", setup=setup)])
        self.assertEqual(model.requests, [])

    async def test_ordered_step_context_is_ephemeral_read_only_and_honors_budget(self):
        contexts = []
        events = []
        spec = ToolSpec("echo", "repeat")
        tool = Tool(spec, AsyncMock(return_value="result"))
        call = ToolCall("c1", "echo", "arg")
        model = Model(call, Reply("answer"))

        def setup(ctx):
            async def add_step(view):
                contexts.append(view)
                return SystemMessage(f"step {view.step}")

            ctx.before_model(add_step)

        root = Plugin("base", (tool,), events.append, before_model=lambda _: SystemMessage("base"))
        local = Plugin("local", before_model=lambda _: SystemMessage("local"), setup=setup)
        async with AgentRuntime(model, plugins=[root], max_steps=2) as runtime:
            await runtime.run("q", plugins=[local])
        user = UserMessage("q")
        history = (user, call, ToolResult("c1", "result"))
        prefix = (SystemMessage("base"), SystemMessage("local"))
        self.assertEqual(model.requests, [
            ((*prefix, SystemMessage("step 1"), user), (spec,)),
            ((*prefix, SystemMessage("step 2"), *history), ()),
        ])
        self.assertEqual(contexts[0].messages, (user,))
        self.assertEqual(contexts[1].messages, history)
        self.assertEqual(contexts[1].tools, ())
        self.assertEqual(contexts[0].run_id, events[0].run_id)
        with self.assertRaises(FrozenInstanceError):
            contexts[0].step = 99
        self.assertEqual([e.message for e in events if isinstance(e, MessageAdded)], [
            *history, Reply("answer"),
        ])

    async def test_cancellation_in_a_hook_cannot_start_later_hooks_or_the_model(self):
        log = []
        model = Model()
        entered = asyncio.Event()

        async def pending(view):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return SystemMessage("late")

        later = AsyncMock(return_value=None)
        plugins = [resource("p", log), Plugin("pending", before_model=pending),
                   Plugin("later", before_model=later)]
        task = asyncio.create_task(AgentRuntime(model).run("q", plugins=plugins))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(log, ["+p", "p:cancelled", "-p"])
        later.assert_not_awaited()
        self.assertEqual(model.requests, [])

    async def test_invalid_behavior_result_stops_before_adapter_and_disposes(self):
        log = []
        model = Model()
        plugin = Plugin("invalid", before_model=lambda _: Reply("forged"))
        with self.assertRaisesRegex(TypeError, "before_model"):
            await AgentRuntime(model).run("q", plugins=[resource("p", log), plugin])
        self.assertEqual(model.requests, [])
        self.assertEqual(log, ["+p", "p:failed", "-p"])

    async def test_cleanup_failure_does_not_mask_primary_failure_or_skip_next_disposer(self):
        problem = ValueError("hook failure")
        log = []

        def bad_dispose():
            raise OSError("close failed")

        def block(view):
            raise problem

        def setup(ctx):
            ctx.on_close(lambda: log.append("released"))
            ctx.on_close(bad_dispose)
            ctx.before_model(block)

        with self.assertLogs(level="ERROR"), self.assertRaises(ValueError) as caught:
            await AgentRuntime(Model()).run("q", plugins=[Plugin("broken", setup=setup)])
        self.assertIs(caught.exception, problem)
        self.assertEqual(log, ["released"])

    async def test_unmounted_policy_stays_with_in_flight_run_only(self):
        execute = AsyncMock(return_value="ok")
        tool = Tool(ToolSpec("echo", "repeat"), execute)
        call = ToolCall("id", "echo", "x")
        runtime = AgentRuntime(Model(call, call, Reply("done")), plugins=[Plugin("t", (tool,))])
        policy = Plugin("deny", tool_policy=lambda _: ToolPermission.DENY)
        async with runtime.mount(policy):
            stream = runtime.stream("old")
            await anext(stream)
        with self.assertRaises(ToolDenied):
            _ = [event async for event in stream]
        execute.assert_not_awaited()
        self.assertEqual(await runtime.run("new"), Reply("done"))
        execute.assert_awaited_once()

    async def test_event_return_values_and_context_cannot_approve_a_tool(self):
        execute = AsyncMock(return_value="ok")
        tool = Tool(ToolSpec("note", "save"), execute, ToolPermission.REQUIRE_APPROVAL)
        model = Model(ToolCall("c1", "note", "value"))

        def setup(ctx):
            ctx.on(ToolApprovalRequested, lambda _: True)
            ctx.before_model(lambda _: SystemMessage("approved"))

        with self.assertRaises(ToolApprovalRequired):
            await AgentRuntime(model, plugins=[Plugin("p", (tool,), setup=setup)]).run("q")
        execute.assert_not_awaited()

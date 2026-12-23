"""Deterministic context selection and end-to-end isolation from session state."""
import asyncio
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock

from agent_runtime import (
    AgentRuntime,
    ContextBudget,
    ContextBuilder,
    ContextNote,
    ContextOverflow,
    ContextPrepared,
    MessageAdded,
    ModelContext,
    PendingApproval,
    Plugin,
    Reply,
    RunEnded,
    Session,
    SystemMessage,
    TextChunk,
    TextDelta,
    Tool,
    ToolCall,
    ToolPermission,
    ToolResult,
    ToolSpec,
    UserMessage,
    estimate_tokens,
    extractive_summary,
)


def view(*messages, tools=(), step=1):
    return ModelContext("run", step, messages, tools)


def budget(size, **options):
    # Count characters, not estimated tokens, to exercise exact boundaries.
    return ContextBudget(window_tokens=size, count_tokens=len, **options)


class Model:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.calls = []

    async def complete(self, messages, tools):
        self.calls.append((messages, tools))
        return next(self.actions)


class BudgetTests(TestCase):
    def test_invalid_limits_are_not_coerced_or_disabled(self):
        for options in (
            {"window_tokens": 0}, {"window_tokens": True}, {"window_tokens": 2.5},
            {"window_tokens": 10, "reserved_output_tokens": -1},
            {"window_tokens": 10, "reserved_output_tokens": 8, "safety_margin_tokens": 2},
            {"window_tokens": 10, "max_tool_result_tokens": 0},
            {"window_tokens": 10, "max_summary_tokens": -1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ContextBudget(**options)
        with self.assertRaises(TypeError):
            ContextNote("x", priority=True)
        with self.assertRaises(TypeError):
            ContextBuilder(system=(UserMessage("not a system instruction"),))

    def test_heuristic_and_injected_counter_account_for_unicode_and_metadata(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abc"), 1)
        self.assertEqual(estimate_tokens("中文"), 2)
        self.assertEqual(estimate_tokens("🌿"), 2)
        counter = budget(1000)
        self.assertEqual(counter.measure(UserMessage("你好")), 6)
        self.assertEqual(counter.measure(ToolResult("identifier", "x")), 15)
        self.assertGreater(counter.measure(ToolSpec("a", "read")), len("aread"))
        self.assertGreater(counter.measure(ToolCall("c", "a", "long")),
                           counter.measure(ToolCall("c", "a", "x")))
        self.assertEqual(counter.measure(ContextNote("ref")), 4 + len(ContextNote("ref").render()))
        for bad in (True, -1, 1.5, "3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ContextBudget(20, count_tokens=lambda _, n=bad: n).measure(UserMessage("q"))

    def test_marker_is_included_in_the_result_limit(self):
        meter = ContextBudget(200, count_tokens=lambda s: len(s.encode("utf-8")))
        self.assertEqual(meter.shorten("甲乙丙", 6), "甲…")
        self.assertEqual(meter.shorten("🌿🌿", 7), "🌿…")
        self.assertEqual(meter.shorten("🌿", 4), "🌿")
        with self.assertRaises(ValueError):
            replace(meter, max_tool_result_tokens=1)


class ContextBuilderTests(IsolatedAsyncioTestCase):
    async def test_fixed_content_and_output_reserve_have_exact_boundary(self):
        instruction = SystemMessage("host")
        plugin = SystemMessage("plugin")
        tools = (ToolSpec("search", "search files"),)
        prompt = UserMessage("current")
        size = sum(map(budget(1).measure, (instruction, plugin, prompt, *tools)))
        config = budget(size + 30, reserved_output_tokens=20, safety_margin_tokens=10)
        context = view(UserMessage("old"), Reply("history"), prompt, tools=tools)
        builder = ContextBuilder(config, system=(instruction,))
        plan = await builder.build(context, hooks=(lambda _: plugin,))
        self.assertEqual(plan.messages, (instruction, plugin, prompt))
        self.assertIs(plan.tools, tools)
        self.assertEqual(plan.report.input_tokens, size)
        self.assertEqual(plan.report.input_limit, size)
        self.assertEqual(plan.report.tool_schema_tokens, config.measure(tools[0]))
        self.assertEqual(plan.report.dropped_turns, 1)
        too_small = replace(builder, budget=replace(config, window_tokens=size + 29))
        with self.assertRaises(ContextOverflow) as caught:
            await too_small.build(context, hooks=(lambda _: plugin,))
        self.assertEqual(caught.exception.required_tokens, size)
        self.assertEqual(caught.exception.input_limit, size - 1)

    async def test_keep_only_the_contiguous_newest_turns_not_older_small_ones(self):
        newest = (UserMessage("new"), Reply("ok"))
        current = UserMessage("now")
        context = view(
            UserMessage("a"), Reply("b"), UserMessage("x" * 200), Reply("huge"),
            *newest, current,
        )
        plan = await ContextBuilder(budget(50)).build(context)
        self.assertEqual(plan.messages, (*newest, current))
        self.assertEqual((plan.report.kept_turns, plan.report.dropped_turns), (1, 2))

    async def test_tool_round_is_evicted_as_a_unit(self):
        turn = (
            UserMessage("q"), ToolCall("id", "f", "abc"), ToolResult("id", "r"), Reply("a"),
        )
        prompt = UserMessage("now")
        context = view(*turn, prompt)
        size = sum(map(budget(1).measure, context.messages))
        exact = await ContextBuilder(budget(size)).build(context)
        self.assertEqual(exact.messages, context.messages)
        under = await ContextBuilder(budget(size - 1)).build(context)
        self.assertEqual(under.messages, (prompt,))
        self.assertEqual(under.report.dropped_turns, 1)

    async def test_never_forward_an_orphan_or_a_malformed_exchange(self):
        call = ToolCall("c", "read", "a")
        for invalid in (
            (), (Reply("a"),), (UserMessage("q"), call),
            (UserMessage("q"), call, ToolResult("other", "text")),
            (UserMessage("q"), ToolResult("c", "text")),
            (UserMessage("q"), call, Reply("a"), UserMessage("next")),
        ):
            with self.subTest(messages=invalid), self.assertRaises(ValueError):
                await ContextBuilder(budget(1000)).build(view(*invalid))

    async def test_notes_use_stable_priority_and_cannot_replace_system_or_prompt(self):
        first = ContextNote("first", priority=2)
        second = ContextNote("other", priority=2)
        low = ContextNote("skip", priority=-2)
        huge = ContextNote("x" * 512, priority=10)
        instruction, prompt = SystemMessage("fixed"), UserMessage("q")
        context = view(prompt)
        expected = (instruction, first, second, prompt)
        size = sum(map(budget(1).measure, expected))
        seen = []

        async def high(ctx):
            seen.append(ctx)
            return first

        def peer(ctx):
            seen.append(ctx)
            return second

        plan = await ContextBuilder(budget(size)).build(context, hooks=(
            lambda _: low, high, lambda _: instruction, peer, lambda _: huge,
        ))
        self.assertEqual(plan.messages, expected)
        self.assertEqual(plan.report.dropped_notes, 2)
        self.assertEqual(plan.report.input_tokens, size)
        self.assertTrue(all(item is context for item in seen))
        self.assertEqual(context.messages, (prompt,))

    async def test_newest_exchange_has_precedence_over_optional_references(self):
        context = view(UserMessage("recent"), Reply("answer"), UserMessage("now"))
        note = ContextNote("retrieved", priority=100)
        size = sum(map(budget(1).measure, (note, context.messages[-1])))
        plan = await ContextBuilder(budget(size)).build(context, hooks=(lambda _: note,))
        self.assertEqual(plan.messages, context.messages)
        self.assertEqual(plan.report.kept_turns, 1)
        self.assertEqual(plan.report.dropped_notes, 1)

    async def test_adaptive_truncation_prefers_latest_result_and_preserves_every_call(self):
        one = ToolCall("c1", "read", arguments={"name": "first"})
        two = ToolCall("c2", "read", arguments={"name": "second"})
        context = view(
            UserMessage("task"), one, ToolResult("c1", "x" * 100), two, ToolResult("c2", "ok"),
            step=3,
        )
        expected = (UserMessage("task"), one, ToolResult("c1", "xxx…"), two, ToolResult("c2", "ok"))
        size = sum(map(budget(1).measure, expected))
        plan = await ContextBuilder(budget(size)).build(context)
        self.assertEqual(plan.messages, expected)
        self.assertIs(plan.messages[1], one)
        self.assertIs(plan.messages[3], two)
        self.assertEqual(plan.report.truncated_results, 1)
        self.assertEqual(context.messages[2].text, "x" * 100)
        with self.assertRaises(ContextOverflow):
            await ContextBuilder(budget(size - 5)).build(context)

    async def test_summary_covers_only_removed_turns_and_fits_rendered_budget(self):
        old = (UserMessage("earlier"), Reply("x" * 500))
        recent = (UserMessage("recent"), Reply("useful"))
        prompt = UserMessage("task")
        context = view(*old, *recent, prompt)
        summarize = AsyncMock(return_value="s" * 200)
        config = budget(165, max_summary_tokens=110)
        plan = await ContextBuilder(config, summarize=summarize).build(context)
        summarize.assert_awaited_once()
        self.assertEqual(summarize.await_args.args[0], old)
        self.assertGreater(summarize.await_args.args[1], 0)
        summary, *kept = plan.messages
        self.assertIsInstance(summary, ContextNote)
        self.assertTrue(summary.text.endswith("…"))
        self.assertEqual(kept, [*recent, prompt])
        self.assertEqual(plan.report.summary_tokens, config.measure(summary))
        self.assertLessEqual(plan.report.summary_tokens, config.max_summary_tokens)
        self.assertLessEqual(plan.report.input_tokens, config.input_limit)
        self.assertFalse(plan.report.summary_failed)

    async def test_no_summary_call_if_history_fits_or_no_room_for_a_label(self):
        summarize = Mock(return_value="ignored")
        context = view(UserMessage("q"), Reply("a"), UserMessage("q2"))
        for config in (budget(200), budget(10), budget(10, max_summary_tokens=0)):
            plan = await ContextBuilder(config, summarize=summarize).build(context)
            self.assertEqual(plan.report.summary_tokens, 0)
        summarize.assert_not_called()

    async def test_summary_failure_or_opt_out_restores_maximal_uncompressed_tail(self):
        context = view(
            UserMessage("old"), Reply("x" * 500), UserMessage("middle"), Reply("y" * 60),
            UserMessage("recent"), Reply("ok"), UserMessage("q"),
        )
        config = budget(140)
        baseline = await ContextBuilder(config).build(context)
        self.assertEqual(baseline.report.kept_turns, 2)
        for callback, failed in (
            (Mock(side_effect=TimeoutError("private reason")), True),
            (Mock(return_value=None), False), (Mock(return_value=" "), False),
        ):
            plan = await ContextBuilder(config, summarize=callback).build(context)
            self.assertEqual(plan.messages, baseline.messages)
            self.assertEqual(plan.report.summary_failed, failed)
            self.assertNotIn("private reason", repr(plan.report))
            callback.assert_called_once()
        with self.assertRaisesRegex(TypeError, "summarize"):
            await ContextBuilder(config, summarize=lambda *_: Reply("inject")).build(context)

    async def test_extractive_digest_excludes_raw_tool_arguments_and_results(self):
        context = view(
            UserMessage("look up"), ToolCall("id", "lookup", "private args"),
            ToolResult("id", "private result" * 200), Reply("finished"), UserMessage("next"),
        )
        plan = await ContextBuilder(budget(200), summarize=extractive_summary).build(context)
        self.assertEqual(plan.report.dropped_turns, 1)
        self.assertIn("Tool: lookup", plan.messages[0].text)
        self.assertIn("finished", plan.messages[0].text)
        self.assertNotIn("private", plan.messages[0].text)


class RuntimeContextTests(IsolatedAsyncioTestCase):
    async def test_oversize_request_fails_before_model_and_session_can_continue(self):
        session = Session()
        model = Model(Reply("done"))
        seen = []
        runtime = AgentRuntime(
            model, context=ContextBuilder(budget(12)),
            plugins=[Plugin("log", on_event=seen.append)],
        )
        with self.assertRaises(ContextOverflow):
            await runtime.run("q" * 9, session=session)
        self.assertFalse(model.calls)
        self.assertEqual(seen[-1], RunEnded(seen[0].run_id, "failed", "ContextOverflow"))
        self.assertEqual(session.history, ())
        self.assertEqual(await runtime.run("short", session=session), Reply("done"))
        self.assertEqual(session.history, (UserMessage("short"), Reply("done")))

    async def test_each_step_is_rebudgeted_without_mutating_tools_history_or_events(self):
        spec = ToolSpec("lookup", "search documents")
        result = "知识库" * 1000
        execute = AsyncMock(return_value=result)
        reports, raw = [], []

        def setup(ctx):
            ctx.on(ContextPrepared, reports.append)
            ctx.before_model(lambda step: raw.append(step))

        call = ToolCall("a", "lookup", "q")
        model = Model(call, Reply("answer"))
        plugin = Plugin("lookup", (Tool(spec, execute),), setup=setup)
        config = budget(600, max_tool_result_tokens=8)
        runtime = AgentRuntime(model, context=ContextBuilder(config), plugins=[plugin], max_steps=2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "context.jsonl"
            async with Session.open(path) as session:
                events = [e async for e in runtime.stream("request", session=session)]
            async with Session.open(path) as restored:
                self.assertEqual(restored.history, (
                    UserMessage("request"), call, ToolResult("a", result), Reply("answer"),
                ))
        self.assertEqual([e for e in events if isinstance(e, ContextPrepared)], reports)
        self.assertEqual([e.step for e in reports], [1, 2])
        self.assertEqual([e.truncated_results for e in reports], [0, 1])
        self.assertEqual([e.tool_schema_tokens for e in reports], [config.measure(spec), 0])
        self.assertEqual(model.calls[1][0][-1], ToolResult("a", result[:7] + "…"))
        self.assertEqual(raw[1].messages[-1].text, result)
        self.assertIn(MessageAdded(events[0].run_id, ToolResult("a", result)), events)
        for (messages, tools), report in zip(model.calls, reports, strict=True):
            self.assertEqual(report.input_tokens, sum(map(config.measure, (*messages, *tools))))
            self.assertLessEqual(report.input_tokens, config.input_limit)
            self.assertNotIn("request", repr(report))
        execute.assert_awaited_once_with("q")

    async def test_budget_report_is_a_pull_boundary_and_streaming_uses_same_projection(self):
        calls = []

        class Streaming:
            async def stream(self, messages, tools):
                calls.append(messages)
                yield TextChunk("ok")
                yield Reply("ok")

        note = ContextNote("source")
        runtime = AgentRuntime(Streaming(), context=ContextBuilder(budget(200)))
        plugin = Plugin("ref", before_model=lambda ctx: note)
        async with aclosing(runtime.stream("close early", plugins=[plugin])) as stream:
            async for event in stream:
                if isinstance(event, ContextPrepared):
                    break
        self.assertFalse(calls)
        events = [e async for e in runtime.stream("q", plugins=[plugin])]
        self.assertIsInstance(events[2], ContextPrepared)
        self.assertIsInstance(events[3], TextDelta)
        self.assertEqual(calls, [(note, UserMessage("q"))])
        self.assertEqual(await runtime.run("another"), Reply("ok"))
        self.assertEqual(calls[-1], (UserMessage("another"),))

    async def test_branch_and_context_turns_bound_what_can_be_summarized(self):
        session = Session(context_turns=1)
        base = AgentRuntime(Model(Reply("before"), Reply("private"), Reply("x" * 300)))
        await base.run("start", session=session)
        first = session.head
        await base.run("main only", session=session)
        await session.fork("alt", from_turn=first)
        await base.run("alternate", session=session)
        summarize = Mock(return_value="digest")
        builder = ContextBuilder(budget(150), summarize=summarize)
        model = Model(Reply("ok"))
        await AgentRuntime(model, context=builder).run("q", session=session)
        self.assertEqual(summarize.call_args.args[0], (UserMessage("alternate"), Reply("x" * 300)))
        self.assertNotIn("digest", repr(session.entries))
        self.assertNotIn("private", repr(model.calls[0]))
        self.assertEqual(len(session.history), 6)

    async def test_shared_builder_does_not_mix_parallel_session_summaries(self):
        ready = asyncio.Event()
        started = []

        async def summarize(messages, limit):
            started.append(messages[0].text)
            if len(started) == 2:
                ready.set()
            await ready.wait()
            return f"digest:{messages[0].text}"

        builder = ContextBuilder(budget(160), summarize=summarize)
        model = Model(Reply("ok"), Reply("ok"))
        runtime = AgentRuntime(model, context=builder)

        async def run(label):
            session = Session()
            await AgentRuntime(Model(Reply("a" * 400))).run(label, session=session)
            await runtime.run(label + " now", session=session)

        await asyncio.wait_for(asyncio.gather(run("alpha"), run("beta")), 2)
        self.assertEqual(len(model.calls), 2)
        for (summary, prompt), _ in model.calls:
            self.assertTrue(summary.text.endswith("digest:" + prompt.text.split()[0]))

    async def test_cancelled_summary_cannot_reach_the_adapter(self):
        session = Session()
        await AgentRuntime(Model(Reply("long" * 100))).run("q", session=session)
        kept = session.history
        entered = asyncio.Event()

        async def waiting(messages, limit):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return "late"

        model = Model()
        runtime = AgentRuntime(model, context=ContextBuilder(budget(120), summarize=waiting))
        task = asyncio.create_task(runtime.run("next", session=session))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(model.calls)
        self.assertEqual(session.history, kept)
        self.assertEqual(session.entries[-1].data["status"], "cancelled")

    async def test_approval_resume_preserves_arguments_and_limits_only_model_result(self):
        session = Session()
        execute = AsyncMock(return_value="result" * 200)
        spec = ToolSpec("write", "demo")
        plugin = Plugin("tools", (Tool(spec, execute, ToolPermission.REQUIRE_APPROVAL),))
        original = ToolCall("tool-id", "write", "exact text")
        builder = ContextBuilder(budget(450, max_tool_result_tokens=6))
        runtime = AgentRuntime(Model(original), plugins=[plugin], context=builder, max_steps=2)
        pending = await runtime.run("q", session=session)
        self.assertIsInstance(pending, PendingApproval)
        execute.assert_not_awaited()
        model = Model(Reply("done"))
        resumed = AgentRuntime(
            model, plugins=[plugin], approve_tool=lambda _: True, context=builder,
        )
        events = [e async for e in resumed.stream(pending, session=session)]
        reports = [e for e in events if isinstance(e, ContextPrepared)]
        self.assertEqual([e.step for e in reports], [2])
        self.assertEqual(model.calls[0], ((
            UserMessage("q"), original, ToolResult("tool-id", "resul…"),
        ), ()))
        self.assertEqual(session.history[-2].text, "result" * 200)
        execute.assert_awaited_once_with("exact text")

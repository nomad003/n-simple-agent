"""An approval is a durable proposal, not a durable permission or a retry ticket."""
import asyncio
import threading
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from agent_runtime import (
    AgentRuntime,
    MessageAdded,
    PendingApproval,
    Plugin,
    Reply,
    RunEnded,
    Session,
    SessionConflict,
    StepLimitExceeded,
    Tool,
    ToolApprovalRequested,
    ToolCall,
    ToolDenied,
    ToolPermission,
    ToolResult,
    ToolSpec,
    UserMessage,
)


class Model:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.requests = []

    async def complete(self, messages, tools):
        self.requests.append((messages, tools))
        return next(self.actions)


class SessionApprovalTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "approval.jsonl"
        self.call = ToolCall("id", "add_note", arguments={"title": "周会", "priority": 2})
        self.spec = ToolSpec("add_note", "add a note", parameters={
            "type": "object",
            "properties": {"title": {"type": "string"}, "priority": {"type": "integer"}},
            "required": ["title", "priority"],
        })
        self.execute = AsyncMock(return_value="saved")
        self.tool = Tool(self.spec, self.execute, ToolPermission.REQUIRE_APPROVAL, version="v1")
        self.notes = Plugin("notes", (self.tool,))

    async def pause(self):
        events = []
        runtime = AgentRuntime(
            Model(self.call), plugins=[self.notes, Plugin("log", on_event=events.append)],
        )
        async with Session.open(self.path) as session:
            pending = await runtime.run("create", session=session)
            self.assertIsInstance(pending, PendingApproval)
            self.assertEqual(pending, session.pending)
            self.assertEqual(session.history, ())
            self.assertEqual(session.entries[-1].kind, "approval.requested")
            self.assertEqual(events[-1], RunEnded(pending.run_id, "waiting_approval"))
            self.assertIsInstance(events[-2], ToolApprovalRequested)
            self.execute.assert_not_awaited()
        return pending

    async def test_reopen_requires_host_confirmation_and_never_reissues_model_call(self):
        pending = await self.pause()
        approved = []
        model = Model(Reply("done"))
        async with Session.open(self.path) as session:
            self.assertEqual(session.pending, pending)
            self.execute.assert_not_awaited()
            self.assertEqual(await AgentRuntime(model, plugins=[self.notes]).run(
                pending, session=session,
            ), pending)
            self.assertEqual(model.requests, [])
            self.assertEqual(len(session.entries), 3)

            async def approve(request):
                self.assertEqual(request.run_id, pending.run_id)
                self.assertEqual(request.call, self.call)
                self.assertEqual(session.entries[-1].kind, "approval.requested")
                approved.append(request)
                return True

            async def verify_claim(args):
                self.assertEqual(session.entries[-1].kind, "approval.claimed")
                self.assertIsNone(session.pending)
                self.assertIs(args, approved[-1].call.arguments)
                return "saved"

            self.execute.side_effect = verify_claim
            runtime = AgentRuntime(model, plugins=[self.notes], approve_tool=approve)
            stream = [e async for e in runtime.stream(pending, session=session)]
            self.assertEqual(stream[-1], RunEnded(pending.run_id, "completed"))
            self.assertEqual([e.message for e in stream if isinstance(e, MessageAdded)], [
                ToolResult("id", "saved"), Reply("done"),
            ])
            self.assertEqual(session.head, pending.run_id)
            self.assertEqual(model.requests[0][0], (
                UserMessage("create"), self.call, ToolResult("id", "saved"),
            ))
            self.assertEqual(session.history, (*model.requests[0][0], Reply("done")))
        async with Session.open(self.path) as reopened:
            self.assertEqual(session.entries, reopened.entries)
            self.assertEqual(session.history, reopened.history)
            self.assertIsNone(reopened.pending)
            with self.assertRaises(SessionConflict):
                await runtime.run(pending, session=reopened)
        self.assertEqual(len(approved), 1)
        self.execute.assert_awaited_once()

    async def test_pending_cannot_be_moved_forged_or_resumed_again_after_rejection(self):
        pending = await self.pause()
        approve = Mock(return_value=True)
        runtime = AgentRuntime(Model(), plugins=[self.notes], approve_tool=approve)
        forged = replace(pending, call=ToolCall("id", "add_note", arguments={
            "title": "changed", "priority": 2,
        }))
        async with Session.open(self.path) as session:
            for attempt in (
                session.rewind(None), session.fork("other"), session.checkout("main"),
                runtime.run("new", session=session), runtime.run(forged, session=session),
                runtime.run(pending, session=Session()), session.reject(forged),
            ):
                with self.assertRaises(SessionConflict):
                    await attempt
            await session.reject(pending)
            self.assertEqual(session.turns[pending.run_id].status, "rejected")
            self.assertIsNone(session.pending)
        async with Session.open(self.path) as reopened:
            with self.assertRaises(SessionConflict):
                await runtime.run(pending, session=reopened)
            self.assertFalse(reopened.history)
            await reopened.fork("new")
        approve.assert_not_called()
        self.execute.assert_not_awaited()

    async def test_resume_rechecks_spec_version_and_current_policy(self):
        pending = await self.pause()
        approve = Mock(return_value=True)
        async with Session.open(self.path) as session:
            for modified in (
                replace(self.tool, version="v2"),
                replace(self.tool, spec=replace(self.spec, description="different action")),
            ):
                runtime = AgentRuntime(Model(), plugins=[Plugin("changed", (modified,))],
                                       approve_tool=approve)
                with self.assertRaisesRegex(SessionConflict, "definition or version"):
                    await runtime.run(pending, session=session)
                self.assertEqual(session.pending, pending)
            deny = Plugin("policy", tool_policy=lambda _: ToolPermission.DENY)
            runtime = AgentRuntime(Model(), plugins=[self.notes, deny], approve_tool=approve)
            with self.assertRaises(ToolDenied):
                await runtime.run(pending, session=session)
            self.assertIsNone(session.pending)
        approve.assert_not_called()
        self.execute.assert_not_awaited()

    async def test_weaker_policy_after_restart_still_requires_a_fresh_approval(self):
        pending = await self.pause()
        approve = Mock(return_value=False)
        weaker = replace(self.tool, permission=ToolPermission.ALLOW)
        runtime = AgentRuntime(Model(), plugins=[Plugin("notes", (weaker,))], approve_tool=approve)
        async with Session.open(self.path) as session:
            with self.assertRaises(ToolDenied):
                await runtime.run(pending, session=session)
            self.assertEqual(session.turns[pending.run_id].status, "rejected")
        approve.assert_called_once()
        self.execute.assert_not_awaited()

    async def test_early_close_at_request_keeps_pending_but_never_approves(self):
        approve = Mock(return_value=True)
        runtime = AgentRuntime(Model(self.call), plugins=[self.notes], approve_tool=approve)
        async with (
            Session.open(self.path) as session,
            aclosing(runtime.stream("q", session=session)) as stream,
        ):
            async for event in stream:
                if isinstance(event, ToolApprovalRequested):
                    self.assertEqual(session.pending.call, event.call)
                    break
        async with Session.open(self.path) as reopened:
            self.assertEqual(reopened.pending.call, self.call)
        approve.assert_not_called()
        self.execute.assert_not_awaited()

    async def test_parallel_resume_rejected_and_cancelled_approval_can_be_represented(self):
        pending = await self.pause()
        entered = asyncio.Event()

        async def block(request):
            entered.set()
            await asyncio.Event().wait()

        runtime = AgentRuntime(Model(), plugins=[self.notes], approve_tool=block)
        async with Session.open(self.path) as session:
            first = asyncio.create_task(runtime.run(pending, session=session))
            await asyncio.wait_for(entered.wait(), 2)
            with self.assertRaises(SessionConflict):
                await runtime.run(pending, session=session)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertEqual(session.pending, pending)
            await session.reject(pending)
        self.execute.assert_not_awaited()

    async def test_crash_after_claim_does_not_recreate_an_executable_approval(self):
        pending = await self.pause()
        runtime = AgentRuntime(
            Model(Reply("ok")), plugins=[self.notes], approve_tool=lambda _: True,
        )
        async with Session.open(self.path) as session:
            await runtime.run(pending, session=session)
        lines = self.path.read_bytes().splitlines(keepends=True)
        self.path.write_bytes(b"".join(lines[:4]))  # through approval.claimed, no result
        async with Session.open(self.path) as restored:
            self.assertIsNone(restored.pending)
            self.assertFalse(restored.history)
            self.assertEqual(restored.turns[pending.run_id].status, "interrupted")
            with self.assertRaises(SessionConflict):
                await runtime.run(pending, session=restored)
        self.execute.assert_awaited_once()

    async def test_complete_claim_without_newline_is_never_reopened(self):
        pending = await self.pause()
        runtime = AgentRuntime(
            Model(Reply("ok")), plugins=[self.notes], approve_tool=lambda _: True,
        )
        async with Session.open(self.path) as session:
            await runtime.run(pending, session=session)
        rows = self.path.read_bytes().splitlines()
        self.path.write_bytes(b"\n".join(rows[:4]))
        async with Session.open(self.path) as session:
            self.assertIsNone(session.pending)
            self.assertEqual(session.entries[-2].kind, "approval.claimed")
        async with Session.open(self.path) as recovered:
            self.assertEqual(recovered.turns[pending.run_id].status, "interrupted")
            self.assertIsNone(recovered.pending)
        self.execute.assert_awaited_once()

    async def test_cancel_during_claim_waits_for_disk_and_does_not_start_effect(self):
        pending = await self.pause()
        runtime = AgentRuntime(Model(), plugins=[self.notes], approve_tool=lambda _: True)
        loop = asyncio.get_running_loop()
        entered, release = asyncio.Event(), threading.Event()

        def slow_sync(fd):
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise TimeoutError("test writer was not released")

        async with Session.open(self.path) as session:
            with patch("agent_runtime.session.log.os.fsync", side_effect=slow_sync):
                task = asyncio.create_task(runtime.run(pending, session=session))
                try:
                    await asyncio.wait_for(entered.wait(), 2)
                    task.cancel()
                    await asyncio.sleep(0)
                    self.assertFalse(task.done())
                    with self.assertRaises(SessionConflict):
                        await session.reject(pending)
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            with self.assertRaises(SessionConflict):
                await runtime.run(pending, session=session)
        async with Session.open(self.path) as restored:
            self.assertIsNone(restored.pending)
            self.assertEqual(restored.turns[pending.run_id].status, "interrupted")
        self.execute.assert_not_awaited()

    async def test_session_closed_during_claim_cannot_start_tool_outside_file_lock(self):
        pending = await self.pause()
        runtime = AgentRuntime(Model(), plugins=[self.notes], approve_tool=lambda _: True)
        loop = asyncio.get_running_loop()
        entered, release = asyncio.Event(), threading.Event()

        def slow_sync(fd):
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise TimeoutError("test writer was not released")

        with patch("agent_runtime.session.log.os.fsync", side_effect=slow_sync):
            async with Session.open(self.path) as session:
                task = asyncio.create_task(runtime.run(pending, session=session))
                await asyncio.wait_for(entered.wait(), 2)
                loop.call_soon(release.set)  # Exit the session while the writer is blocked.
            with self.assertRaises(SessionConflict):
                await task
        self.execute.assert_not_awaited()
        async with Session.open(self.path) as reopened:
            self.assertIsNone(reopened.pending)
            self.assertEqual(reopened.turns[pending.run_id].status, "interrupted")

    async def test_failed_claim_never_reaches_tool(self):
        pending = await self.pause()
        runtime = AgentRuntime(Model(), plugins=[self.notes], approve_tool=lambda _: True)
        async with Session.open(self.path) as session:
            with (
                patch("agent_runtime.session.log.os.fsync", side_effect=OSError("write failed")),
                self.assertRaises(OSError),
            ):
                await runtime.run(pending, session=session)
            with self.assertRaises(SessionConflict):
                await runtime.run(pending, session=session)
        self.execute.assert_not_awaited()

    async def test_repeated_call_id_and_budget_are_not_reset_by_resume(self):
        for budget, error in ((3, StepLimitExceeded), (4, ValueError)):
            with self.subTest(budget=budget):
                session = Session()
                first = replace(self.tool, permission=ToolPermission.ALLOW)
                early = replace(self.call, call_id="earlier")
                plugin = Plugin("notes", (first,), tool_policy=lambda c: (
                    ToolPermission.REQUIRE_APPROVAL if c.call_id == "id" else ToolPermission.ALLOW
                ))
                model = Model(early, self.call)
                pause = await AgentRuntime(model, plugins=[plugin], max_steps=budget).run(
                    "q", session=session,
                )
                seen_steps = []
                hook = Plugin(
                    "counter", before_model=lambda ctx, log=seen_steps: log.append(ctx.step),
                )
                resumed = AgentRuntime(
                    Model(early), plugins=[plugin, hook], approve_tool=lambda _: True,
                )
                with self.assertRaises(error):
                    await resumed.run(pause, session=session)
                self.assertEqual(seen_steps, [3])
                self.assertEqual(self.execute.await_count, 2)
                self.execute.reset_mock()

"""Conversation paths, durable replay and failure boundaries via the public API."""
import asyncio
import json
from contextlib import aclosing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agent_runtime import (
    AgentRuntime,
    MessageAdded,
    Plugin,
    Reply,
    RunEnded,
    RunStarted,
    Session,
    SessionConflict,
    SessionCorrupt,
    SystemMessage,
    TextChunk,
    TextDelta,
    Tool,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)


class Script:
    def __init__(self, *items):
        self.items = iter(items)
        self.requests = []

    async def complete(self, messages, tools):
        self.requests.append(messages)
        item = next(self.items)
        if isinstance(item, Exception):
            raise item
        return item


class SessionTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "nested" / "session.jsonl"

    async def test_memory_is_opt_in_and_only_new_messages_are_observed(self):
        model = Script(Reply("a1"), Reply("a2"), Reply("a3"))
        runtime = AgentRuntime(model)
        session = Session()
        await runtime.run("q1", session=session)
        before = session.history
        events = [e async for e in runtime.stream("q2", session=session)]
        await runtime.run("q3")
        self.assertEqual(model.requests, [
            (UserMessage("q1"),), (*before, UserMessage("q2")), (UserMessage("q3"),),
        ])
        self.assertEqual(session.history, (*before, UserMessage("q2"), Reply("a2")))
        self.assertEqual([e.message for e in events if isinstance(e, MessageAdded)], [
            UserMessage("q2"), Reply("a2"),
        ])
        self.assertEqual(session.head, events[0].run_id)
        self.assertEqual(session.turns[session.head].status, "completed")
        with self.assertRaises(TypeError):
            session.entries[0].data["session_id"] = "new"
        with self.assertRaises(TypeError):
            session.branches["main"] = None

    async def test_fork_rewind_checkout_and_detached_nodes_survive_reopening(self):
        model = Script(Reply("一"), Reply("二"), Reply("三"), Reply("四"))
        runtime = AgentRuntime(model)
        async with Session.open(self.path) as session:
            identifier = session.session_id
            await runtime.run("one", session=session)
            base = session.head
            await runtime.run("two", session=session)
            main = session.head
            await session.fork("alternative", from_turn=base)
            self.assertEqual(session.branch, "alternative")
            self.assertEqual(session.head, base)
            await runtime.run("three", session=session)
            alternate = session.head
            self.assertEqual(session.turns[alternate].parent_id, base)
            self.assertNotIn(Reply("二"), model.requests[2])
            await session.rewind(base)
            await runtime.run("four", session=session)
            last = session.head
            self.assertEqual(session.turns[last].parent_id, base)
            self.assertNotIn(Reply("三"), model.requests[3])
            saved = session.entries
            self.assertEqual(session.branches, {"main": main, "alternative": last})
        with self.assertRaises(SessionConflict):
            await session.rewind(None)
        async with Session.open(self.path) as reopened:
            self.assertEqual(reopened.session_id, identifier)
            self.assertEqual(reopened.entries, saved)
            self.assertEqual(reopened.turns, session.turns)
            self.assertEqual(reopened.branch, "alternative")
            self.assertEqual(reopened.history[-1], Reply("四"))
            await reopened.checkout("main")
            self.assertEqual(reopened.history[-1], Reply("二"))
            await reopened.fork("restore", from_turn=alternate)
            self.assertEqual(reopened.history[-1], Reply("三"))
            await reopened.rewind(None)
            self.assertEqual(reopened.history, ())
            self.assertEqual(len(reopened.turns), 4)
        async with Session.open(self.path) as final:
            self.assertEqual(final.branch, "restore")
            self.assertIsNone(final.head)
            self.assertEqual(final.branches["main"], main)
            self.assertEqual(final.branches["alternative"], last)

    async def test_invalid_moves_are_rejected_before_append(self):
        session = Session()
        runtime = AgentRuntime(Script(Reply("a"), Reply("b"), LookupError("failed")))
        await runtime.run("a", session=session)
        await session.fork("other")
        await runtime.run("b", session=session)
        other = session.head
        await session.checkout("main")
        with self.assertRaises(LookupError):
            await runtime.run("bad", session=session)
        failed = session.entries[-1].data["run_id"]
        before = session.entries
        for move in (
            session.checkout("absent"), session.fork("other"), session.fork("  "),
            session.fork("unknown", from_turn="bogus"), session.rewind(other),
            session.fork("failed", from_turn=failed),
        ):
            with self.assertRaises(ValueError):
                await move
        self.assertEqual(before, session.entries)
        self.assertEqual(session.branch, "main")
        self.assertEqual(session.history, (UserMessage("a"), Reply("a")))

    async def test_context_is_a_window_over_whole_turns_not_a_history_rewrite(self):
        call = ToolCall("call", "echo", "input")
        model = Script(Reply("old"), call, Reply("done"), Reply("next"))
        execute = AsyncMock(return_value="result")
        plugin = Plugin("tools", (Tool(ToolSpec("echo", "read"), execute),))
        runtime = AgentRuntime(model, plugins=[plugin])
        async with Session.open(self.path, context_turns=1) as session:
            await runtime.run("first", session=session)
            await runtime.run("second", session=session)
            turn = (UserMessage("second"), call, ToolResult("call", "result"), Reply("done"))
            self.assertEqual(session.context, turn)
            self.assertEqual(len(session.history), 6)
            await runtime.run("third", session=session)
            self.assertEqual(model.requests[-1], (*turn, UserMessage("third")))
        async with Session.open(self.path, context_turns=0) as reopened:
            self.assertEqual(reopened.context, ())
            self.assertEqual(reopened.history, session.history)
            self.assertEqual(reopened.history[2:6], turn)
        execute.assert_awaited_once()
        for invalid in (True, -1, 0.1):
            with self.assertRaises(ValueError):
                Session(context_turns=invalid)

    async def test_commits_precede_observers_and_previews_never_become_facts(self):
        class Model:
            async def stream(self, messages, tools):
                yield TextChunk("discarded preview")
                yield Reply("final")

        session = Session()
        snapshots = []

        def observe(event):
            if isinstance(event, MessageAdded):
                snapshots.append((event.message, session.history))
            raise RuntimeError("trace down")

        plugin = Plugin("trace", on_event=observe, before_model=lambda _: SystemMessage("hidden"))
        runtime = AgentRuntime(Model(), plugins=[plugin])
        with self.assertLogs(level="ERROR"):
            self.assertEqual(await runtime.run("user", session=session), Reply("final"))
        self.assertEqual(snapshots, [(UserMessage("user"), ()), (Reply("final"), session.history)])
        self.assertEqual(session.history, (UserMessage("user"), Reply("final")))
        self.assertEqual([e.kind for e in session.entries], [
            "session.created", "turn.started", "turn.completed",
        ])
        self.assertNotIn("discarded preview", str(session.entries))
        self.assertNotIn("hidden", str(session.entries))

    async def test_close_and_model_failure_keep_only_successful_turns_in_context(self):
        class Model:
            async def stream(self, messages, tools):
                yield TextChunk("draft")
                raise RuntimeError("private failure details")

        runtime = AgentRuntime(Model())
        async with Session.open(self.path) as session:
            async with aclosing(runtime.stream("closed", session=session)) as stream:
                async for event in stream:
                    if isinstance(event, TextDelta):
                        break
            with self.assertRaisesRegex(RuntimeError, "private failure"):
                await runtime.run("failed", session=session)
            self.assertEqual([t.status for t in session.turns.values()], ["cancelled", "failed"])
            self.assertFalse(session.history)
        self.assertNotIn(b"private failure", self.path.read_bytes())
        async with Session.open(self.path) as reopened:
            model = Script(Reply("success"))
            await AgentRuntime(model).run("new", session=reopened)
            self.assertEqual(model.requests, [(UserMessage("new"),)])
            self.assertEqual(len(reopened.turns), 3)

    async def test_close_on_reply_is_already_committed_and_releases_lease(self):
        runtime = AgentRuntime(Script(Reply("ok")))
        session = Session()
        async with aclosing(runtime.stream("prompt", session=session)) as stream:
            async for event in stream:
                if isinstance(event, MessageAdded) and isinstance(event.message, Reply):
                    self.assertEqual(session.history[-1], event.message)
                    break
        await session.fork("new")
        self.assertEqual(len(session.turns), 1)
        self.assertEqual(session.turns[session.head].status, "completed")

    async def test_session_has_one_writer_and_stream_lease_ends_before_terminal_delivery(self):
        async with Session.open(self.path) as session:
            with self.assertRaises(SessionConflict):
                async with Session.open(self.path):
                    self.fail("second file writer")
            runtime = AgentRuntime(Script(Reply("ok"), Reply("other")))
            async with aclosing(runtime.stream("q", session=session)) as stream:
                self.assertIsInstance(await anext(stream), RunStarted)
                with self.assertRaises(SessionConflict):
                    await runtime.run("racing", session=session)
                with self.assertRaises(SessionConflict):
                    await session.fork("racing")
                async for event in stream:
                    if isinstance(event, RunEnded):
                        await session.fork("safe")
            self.assertEqual(await runtime.run("second", session=session), Reply("other"))

    async def test_incomplete_utf8_tail_is_physically_removed_before_new_writes(self):
        runtime = AgentRuntime(Script(Reply("one"), Reply("two")))
        async with Session.open(self.path) as session:
            await runtime.run("first", session=session)
        valid = self.path.read_bytes()
        self.path.write_bytes(valid + b'{"torn":"\xe4\xbd')
        async with Session.open(self.path) as repaired:
            await runtime.run("second", session=repaired)
        self.assertTrue(self.path.read_bytes().startswith(valid))
        async with Session.open(self.path) as after:
            self.assertEqual(len(after.history), 4)
            self.assertEqual([e.sequence for e in after.entries], [1, 2, 3, 4, 5])

    async def test_corruption_is_not_a_truncated_tail_or_an_implicit_reset(self):
        async with Session.open(self.path) as session:
            await AgentRuntime(Script(Reply("ok"))).run("prompt", session=session)
        header, start, finish = self.path.read_bytes().splitlines(keepends=True)
        bad_end = json.loads(finish)
        bad_end["data"]["run_id"] = "other"
        for data in (
            b"not a session", b"{}\n", header + start + b"not json\n",
            header + finish, header + start + start,
            header + start + json.dumps(bad_end).encode() + b"\n",
            header + start.replace(b'"v": 1', b'"v": 2'),
            header + start.replace(b'"v": 1', b'"v": 1, "v": 1'),
        ):
            with self.subTest(data=data):
                self.path.write_bytes(data)
                with self.assertRaises(SessionCorrupt):
                    async with Session.open(self.path):
                        self.fail("corrupt log accepted")
                self.assertEqual(self.path.read_bytes(), data)

    async def test_recovery_closes_crashed_run_once_and_never_replays_its_tool(self):
        execute = AsyncMock(return_value="effect")
        plugin = Plugin("once", (Tool(ToolSpec("save", "demo"), execute),))
        model = Script(ToolCall("c", "save", "x"), Reply("ok"))
        async with Session.open(self.path) as session:
            await AgentRuntime(model, plugins=[plugin]).run("q", session=session)
            run_id = session.head
        lines = self.path.read_bytes().splitlines(keepends=True)
        for count in (2, 3, 4):  # Before tool, during tool, after result but before reply.
            with self.subTest(count=count):
                self.path.write_bytes(b"".join(lines[:count]))
                async with Session.open(self.path) as recovered:
                    self.assertEqual(recovered.turns[run_id].status, "interrupted")
                    self.assertEqual(recovered.entries[-1].kind, "turn.aborted")
                    self.assertEqual(recovered.history, ())
                async with Session.open(self.path) as again:
                    self.assertEqual(recovered.entries, again.entries)
        execute.assert_awaited_once()
        self.assertEqual(len(model.requests), 2)

    async def test_write_failure_does_not_publish_reply_or_reuse_uncertain_log(self):
        events = []
        runtime = AgentRuntime(
            Script(Reply("answer")), plugins=[Plugin("log", on_event=events.append)],
        )
        async with Session.open(self.path) as session:
            with (
                patch("agent_runtime.session.log.os.fsync", side_effect=[None, OSError("disk")]),
                self.assertRaisesRegex(OSError, "disk"),
            ):
                await runtime.run("ask", session=session)
            self.assertEqual(session.history, ())
            self.assertEqual(events[-1], RunEnded(events[0].run_id, "failed", "OSError"))
            self.assertFalse(any(
                isinstance(e, MessageAdded) and isinstance(e.message, Reply) for e in events
            ))
            with self.assertRaises(SessionConflict):
                await session.fork("retry")

    async def test_real_task_cancellation_aborts_run_and_releases_session(self):
        entered = asyncio.Event()

        class Waiting:
            async def complete(self, messages, tools):
                entered.set()
                await asyncio.Event().wait()

        async with Session.open(self.path) as session:
            task = asyncio.create_task(AgentRuntime(Waiting()).run("prompt", session=session))
            await asyncio.wait_for(entered.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(session.entries[-1].data["status"], "cancelled")
            self.assertFalse(session.history)
            await session.fork("after-cancellation")

"""Offline tests for scoped, durable and explicitly approved user memory."""
import asyncio
import sqlite3
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from agent_runtime import (
    AgentRuntime,
    ChatRequest,
    ChatRuntime,
    ChatSessions,
    ContextBudget,
    ContextBuilder,
    ContextNote,
    ContextPrepared,
    ModelProtocolError,
    PendingApproval,
    Plugin,
    Reply,
    Session,
    SessionConflict,
    SystemMessage,
    Tool,
    ToolCall,
    ToolDenied,
    ToolPermission,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from plugins.memory import Memory, MemoryStore, memory_plugin


class Model:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.requests = []

    async def complete(self, messages, tools):
        self.requests.append((messages, tools))
        return next(self.actions, Reply("ok"))


class MemoryTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "private" / "memory.sqlite3"
        self.store = MemoryStore(self.path)

    async def test_reopen_replace_and_forget_are_scoped_by_exact_principal(self):
        await self.store.remember("a", "project", "old")
        await self.store.remember("a", "project", "new")
        await self.store.remember("A", "project", "other")
        reopened = MemoryStore(self.path)
        self.assertEqual(await reopened.search("a", "PROJECT"), (Memory("project", "new"),))
        self.assertEqual(await reopened.search("a", "old"), ())
        self.assertEqual(await reopened.search("A", "new"), ())
        self.assertTrue(await reopened.forget("a", "project"))
        self.assertFalse(await reopened.forget("a", "project"))
        self.assertEqual(await self.store.search("a", "project"), ())
        self.assertEqual(await self.store.search("A", "project"), (Memory("project", "other"),))

    async def test_chinese_bigram_unicode_word_ranking_and_top_k(self):
        for key, value in (
            ("周报项目", "云雀"), ("lang", "Python 3.11"), ("部署", "适用于周报"),
            ("a", "周报"), ("b", "周报"), ("unrelated", "JavaScript"),
        ):
            await self.store.remember("u", key, value)
        matches = await self.store.search("u", "帮我写一份周报", limit=3)
        self.assertEqual([m.key for m in matches], ["周报项目", "a", "b"])
        self.assertEqual(
            await self.store.search("u", "ＰＹＴＨＯＮ?"), (Memory("lang", "Python 3.11"),),
        )
        self.assertEqual(await self.store.search("u", "Java"), ())
        self.assertEqual(await self.store.search("u", "你好"), ())
        self.assertEqual(await self.store.search("u", "   !!!"), ())

    async def test_invalid_ids_values_and_limits_are_rejected(self):
        for bad in ("", "  ", None):
            with self.subTest(user=bad), self.assertRaises(ValueError):
                await self.store.remember(bad, "k", "v")
            with self.assertRaises(ValueError):
                memory_plugin(self.store, user_id=bad)
        for limit in (0, -1, 21, 0.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                await self.store.search("u", "query", limit=limit)
        for key, value in ((" ", "ok"), ("ok", " "), ("x" * 129, "ok"), ("x", "v" * 1025)):
            with self.assertRaises(ValueError):
                await self.store.remember("u", key, value)
        with self.assertRaises(TypeError):
            memory_plugin(self.store, user_id="alice", allow_writes="false")

    async def test_concurrent_connections_cannot_overwrite_another_users_fact(self):
        owners = [f"team/{number}" for number in range(8)]
        await asyncio.gather(*(
            self.store.remember(owner, "timezone", f"zone-{i}") for i, owner in enumerate(owners)
        ))
        results = await asyncio.gather(*(self.store.search(owner, "timezone") for owner in owners))
        self.assertEqual(results, [(Memory("timezone", f"zone-{i}"),) for i in range(8)])

    async def test_current_question_drives_recall_not_old_messages_or_tool_output(self):
        await self.store.remember("a", "language", "Python")
        await self.store.remember("a", "project", "private")
        session = Session()
        await AgentRuntime(Model()).run("project", session=session)
        plugin = memory_plugin(self.store, user_id="a", priority=8)
        model = Model(ToolCall("c", "lookup", "project"), Reply("ok"))
        tool = Tool(ToolSpec("lookup", "read"), AsyncMock(return_value="project"))
        runtime = AgentRuntime(model, plugins=[plugin, Plugin("lookup", (tool,))])
        await runtime.run("language?", session=session)
        for messages, _ in model.requests:
            note, = [m for m in messages if isinstance(m, ContextNote)]
            self.assertEqual(note.priority, 8)
            self.assertIn("Python", note.text)
            self.assertNotIn("private", note.text)
            self.assertFalse(any(isinstance(m, SystemMessage) for m in messages))
        self.assertNotIn("Python", repr(session.entries))
        self.assertNotIn("Saved facts", repr(session.history))

    async def test_request_plugins_keep_simultaneous_conversations_and_metadata_isolated(self):
        await self.store.remember("alice", "project", "Oriole")
        await self.store.remember("bob", "project", "Pine")

        class Preview:
            async def complete(self, messages, tools):
                await asyncio.sleep(0)
                return Reply(" | ".join(m.text for m in messages if isinstance(m, ContextNote))
                             or "nothing")

        chat = ChatRuntime(AgentRuntime(Preview()), request_plugins=lambda ctx: (
            memory_plugin(self.store, user_id=ctx.user_id),
        ))
        forged = ChatRequest("project", metadata={"user_id": "alice", "allow_writes": True})
        alice, bob, jane = await asyncio.gather(*(
            chat.run(forged, user_id=user) for user in ("alice", "bob", "jane")
        ))
        self.assertIn("Oriole", alice.reply)
        self.assertNotIn("Pine", alice.reply)
        self.assertIn("Pine", bob.reply)
        self.assertNotIn("Oriole", bob.reply)
        self.assertEqual(jane.reply, "nothing")
        again = await chat.run(ChatRequest("project"), user_id="alice")
        self.assertNotEqual(again.session_id, alice.session_id)
        self.assertEqual(again.reply, alice.reply)

    async def test_read_only_default_does_not_store_prompts_or_create_write_tools(self):
        plugin = memory_plugin(self.store, user_id="u")
        model = Model(Reply("ok"), ToolCall("id", "memory_save", arguments={"key": "x"}))
        runtime = AgentRuntime(model, plugins=[plugin])
        self.assertEqual(runtime.tool_specs(), ())
        await runtime.run("private chat")
        self.assertEqual(model.requests[0], ((UserMessage("private chat"),), ()))
        with self.assertRaisesRegex(ValueError, "unknown tool"):
            await runtime.run("try to write")
        self.assertEqual(await self.store.search("u", "private chat"), ())

    async def test_cancelled_operation_drains_its_connection_and_propagates_cancellation(self):
        loop = asyncio.get_running_loop()
        started, finished = asyncio.Event(), asyncio.Event()
        release = threading.Event()

        def delayed(*_):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise TimeoutError("test reader did not resume")
            loop.call_soon_threadsafe(finished.set)
            return ()

        with patch("plugins.memory.store.retrieve", side_effect=delayed):
            task = asyncio.create_task(self.store.search("u", "project"))
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                task.cancel()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
            finally:
                release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(finished.is_set())
        await self.store.remember("u", "project", "after")
        self.assertEqual(await self.store.search("u", "project"), (Memory("project", "after"),))

    async def test_optional_recall_failure_is_isolated_but_failed_write_is_not_success(self):
        error = sqlite3.OperationalError("private details")
        model = Model(Reply("ok"), ToolCall("id", "memory_save", arguments={
            "key": "project", "value": "example",
        }))
        plugin = memory_plugin(self.store, user_id="u", allow_writes=True)
        runtime = AgentRuntime(model, plugins=[plugin], approve_tool=lambda _: True)
        with (
            patch.object(self.store, "search", side_effect=error),
            self.assertLogs("plugins.memory", level="WARNING") as logs,
        ):
            self.assertEqual(await runtime.run("project"), Reply("ok"))
        self.assertNotIn("private details", str(logs.output))
        self.assertEqual(model.requests[0][0], (UserMessage("project"),))
        with patch.object(self.store, "remember", side_effect=error), self.assertRaises(
            sqlite3.OperationalError,
        ):
            await runtime.run("save")
        self.assertEqual(await self.store.search("u", "project"), ())

    async def test_optional_recall_can_be_dropped_without_altering_memory(self):
        await self.store.remember("u", "project", "large " * 100)
        plugin = memory_plugin(self.store, user_id="u")
        model = Model()
        runtime = AgentRuntime(model, plugins=[plugin], context=ContextBuilder(ContextBudget(40)))
        events = [event async for event in runtime.stream("project")]
        report = next(e for e in events if isinstance(e, ContextPrepared))
        self.assertEqual(report.dropped_notes, 1)
        self.assertEqual(model.requests[0][0], (UserMessage("project"),))
        self.assertEqual((await self.store.search("u", "project"))[0].value, "large " * 100)


class MemoryApprovalTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "memory.sqlite3"
        self.store = MemoryStore(self.path)
        self.save = ToolCall("s", "memory_save", arguments={"key": "project", "value": "Oriole"})
        self.forget = ToolCall("f", "memory_forget", arguments={"key": "project"})
        self.plugin = memory_plugin(self.store, user_id="alice", allow_writes=True)

    async def test_model_cannot_specify_owner_or_approval_and_denial_never_writes(self):
        approve = Mock(return_value=True)
        for field in ("user_id", "owner", "approved", "path"):
            call = ToolCall("s", "memory_save", arguments={**self.save.arguments, field: "bob"})
            runtime = AgentRuntime(Model(call), plugins=[self.plugin], approve_tool=approve)
            with self.subTest(field=field), self.assertRaises(ModelProtocolError):
                await runtime.run("save")
        guard = Plugin("deny", tool_policy=lambda _: ToolPermission.DENY)
        runtime = AgentRuntime(Model(self.save), plugins=[self.plugin, guard], approve_tool=approve)
        with self.assertRaises(ToolDenied):
            await runtime.run("save")
        approve.assert_not_called()
        self.assertEqual(await self.store.search("alice", "project"), ())
        self.assertEqual(await self.store.search("bob", "project"), ())

    async def test_rejected_save_and_forget_do_not_modify_records(self):
        await self.store.remember("alice", "project", "before")
        approve = AsyncMock(return_value=False)
        runtime = AgentRuntime(
            Model(self.save, self.forget), plugins=[self.plugin], approve_tool=approve,
        )
        for _ in range(2):
            with self.assertRaises(ToolDenied):
                await runtime.run("change", session=Session())
        self.assertEqual(approve.await_count, 2)
        self.assertEqual(
            await self.store.search("alice", "project"), (Memory("project", "before"),),
        )

    async def test_paused_write_is_bound_to_the_same_principal_and_database(self):
        session = Session()
        runtime = AgentRuntime(Model(self.save), plugins=[self.plugin])
        pending = await runtime.run("save", session=session)
        self.assertIsInstance(pending, PendingApproval)
        self.assertEqual(await self.store.search("alice", "project"), ())
        other = MemoryStore(self.root / "other.sqlite3")
        approve = Mock(return_value=True)
        for target, user in ((other, "alice"), (self.store, "bob")):
            plugin = memory_plugin(target, user_id=user, allow_writes=True)
            reviewer = AgentRuntime(Model(), plugins=[plugin], approve_tool=approve)
            with self.assertRaises(SessionConflict):
                await reviewer.run(pending, session=session)
            self.assertEqual(session.pending, pending)
            self.assertEqual(await target.search(user, "project"), ())
        approve.assert_not_called()

    async def test_chat_resume_persists_once_and_approved_forget_stops_recall(self):
        def chat(model, approve=None):
            db = MemoryStore(self.path)
            return ChatRuntime(
                AgentRuntime(model, approve_tool=approve),
                sessions=ChatSessions(self.root / "sessions"),
                request_plugins=lambda ctx: (
                    memory_plugin(db, user_id=ctx.user_id, allow_writes=True),
                ),
            )

        first = await chat(Model(self.save)).run(ChatRequest("save project"), user_id="alice")
        self.assertEqual(first.status, "waiting_approval")
        self.assertEqual(await self.store.search("alice", "project"), ())
        approve = AsyncMock(return_value=True)
        model = Model(Reply("saved"), self.forget, Reply("removed"), Reply("ok"))
        reviewer = chat(model, approve)
        decision = first.resume_request()
        saved = await reviewer.run(decision, user_id="alice")
        self.assertEqual(saved.reply, "saved")
        self.assertEqual((await self.store.search("alice", "project"))[0].value, "Oriole")
        with self.assertRaises(SessionConflict):
            await reviewer.run(decision, user_id="alice")
        approve.assert_awaited_once()
        self.assertIsInstance(model.requests[0][0][-1], ToolResult)
        await reviewer.run(ChatRequest("forget project"), user_id="alice")
        self.assertIn("Oriole", repr(model.requests[1][0]))
        self.assertEqual(approve.await_count, 2)
        self.assertEqual(await self.store.search("alice", "project"), ())
        await reviewer.run(ChatRequest("project"), user_id="alice")
        self.assertNotIn("Oriole", repr(model.requests[-1][0]))

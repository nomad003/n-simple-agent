"""Black-box chat tests: one execution, scoped history and transport-neutral projections."""
import asyncio
from contextlib import aclosing
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from agent_runtime import (
    AgentRuntime,
    ChatRequest,
    ChatResponse,
    ChatResume,
    ChatRuntime,
    ChatSessionNotFound,
    ChatSessions,
    ChatStarted,
    ContextBudget,
    ContextBuilder,
    ContextNote,
    ContextPrepared,
    MessageAdded,
    Plugin,
    Reply,
    RunEnded,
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


class Model:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    async def complete(self, messages, tools):
        self.requests.append(messages)
        return Reply(next(self.replies, "ok"))


class ChatTests(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name) / "chat"

    async def test_run_collects_the_same_terminal_object_without_a_second_execution(self):
        model = Model("first", "second")
        agent = AgentRuntime(model)
        # The only execution entry allowed to Chat is the agent stream.
        agent.run = AsyncMock(side_effect=AssertionError("unexpected non-streaming path"))
        chat = ChatRuntime(agent)
        captured = []
        stream = chat.stream

        async def observe(*args, **kwargs):
            async for event in stream(*args, **kwargs):
                captured.append(event)
                yield event

        chat.stream = observe
        result = await chat.run(ChatRequest("one"), user_id="a")
        self.assertIs(result, captured[-1])
        self.assertEqual(captured, [
            ChatStarted(result.request_id, result.session_id, result.run_id), result,
        ])
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.reply, "first")
        self.assertIsNone(result.pending)
        with self.assertRaises(ValueError):
            result.resume_request()
        self.assertEqual(model.requests, [(UserMessage("one"),)])
        agent.run.assert_not_awaited()
        # The caller still owns this agent and may use it outside Chat.
        self.assertEqual([e async for e in agent.stream("isolated")][-1].status, "completed")
        self.assertEqual(model.requests[-1], (UserMessage("isolated"),))

    async def test_previews_and_tool_outputs_are_not_concatenated_into_final_answer(self):
        class Streaming:
            async def stream(self, messages, tools):
                if isinstance(messages[-1], UserMessage):
                    yield TextChunk("working...")
                    yield ToolCall("id", "lookup", "query")
                else:
                    yield TextChunk("preview")
                    yield Reply("authoritative answer")

        observations = []
        lookup = AsyncMock(return_value="raw tool data")
        plugin = Plugin("tools", (Tool(ToolSpec("lookup", "read"), lookup),), observations.append)
        agent = AgentRuntime(Streaming(), context=ContextBuilder(ContextBudget(800)))
        chat = ChatRuntime(agent)
        events = [e async for e in chat.stream(ChatRequest("q"), user_id="a", plugins=[plugin])]
        self.assertEqual([type(e) for e in events], [
            ChatStarted, ContextPrepared, TextDelta, ContextPrepared, TextDelta, ChatResponse,
        ])
        start, end = events[0], events[-1]
        self.assertEqual((start.session_id, start.run_id, start.request_id),
                         (end.session_id, end.run_id, end.request_id))
        self.assertEqual(end.reply, "authoritative answer")
        self.assertEqual([e.step for e in events if isinstance(e, TextDelta)], [1, 2])
        self.assertTrue(all(any(e is original for original in observations) for e in events[1:-1]))
        self.assertNotIn("raw tool data", repr(events))
        self.assertIn(MessageAdded(end.run_id, ToolResult("id", "raw tool data")), observations)
        lookup.assert_awaited_once_with("query")
        async with chat.sessions.open("a", end.session_id) as session:
            self.assertEqual(session.history[-1], Reply(end.reply))
            self.assertEqual(len(session.turns), 1)

    async def test_session_selection_and_owner_isolation_for_both_backends(self):
        for root in (None, self.directory):
            with self.subTest(root=root):
                factory = Mock(return_value=())
                model = Model("first", "second", "new")
                chat = ChatRuntime(
                    AgentRuntime(model), sessions=ChatSessions(root), request_plugins=factory,
                )
                first = await chat.run(ChatRequest("one"), user_id="alice")
                follow = ChatRequest("two", session_id=first.session_id)
                with self.assertRaises(ChatSessionNotFound) as foreign:
                    await chat.run(follow, user_id="bob")
                with self.assertRaises(ChatSessionNotFound) as absent:
                    await chat.run(ChatRequest("q", session_id="0" * 32), user_id="alice")
                self.assertEqual(str(foreign.exception), str(absent.exception))
                self.assertEqual(factory.call_count, 1)
                second = await chat.run(follow, user_id="alice")
                third = await chat.run(ChatRequest("unrelated"), user_id="alice")
                self.assertEqual(first.session_id, second.session_id)
                self.assertNotEqual(first.request_id, second.request_id)
                self.assertNotEqual(first.run_id, second.run_id)
                self.assertNotEqual(first.session_id, third.session_id)
                self.assertEqual(model.requests, [
                    (UserMessage("one"),),
                    (UserMessage("one"), Reply("first"), UserMessage("two")),
                    (UserMessage("unrelated"),),
                ])

    async def test_file_session_reopens_exact_branch_and_obeys_history_window(self):
        directory = ChatSessions(self.directory)
        first = ChatRuntime(AgentRuntime(Model()), sessions=directory)
        result = await first.run(ChatRequest("common"), user_id="owner")
        sid = result.session_id
        async with directory.open("owner", sid) as s:
            await s.fork("draft")
        await first.run(ChatRequest("on draft", sid), user_id="owner")
        seen = []
        model = Model()
        reopened = ChatRuntime(
            AgentRuntime(model), sessions=ChatSessions(self.directory, context_turns=1),
            request_plugins=lambda ctx: (Plugin("capture", setup=lambda _: seen.append(ctx)),),
        )
        await reopened.run(ChatRequest("next", sid), user_id="owner")
        self.assertEqual(seen[0].branch, "draft")
        self.assertEqual(model.requests[0], (
            UserMessage("on draft"), Reply("ok"), UserMessage("next"),
        ))
        async with directory.open("owner", sid) as s:
            self.assertEqual(len(s.history), 6)
            await s.checkout("main")
            self.assertEqual(s.history, (UserMessage("common"), Reply("ok")))

    async def test_invalid_or_unknown_file_ids_never_create_or_repair_a_session(self):
        model = Model()
        chat = ChatRuntime(AgentRuntime(model), sessions=ChatSessions(self.directory))
        for selector in ("../wrong", "..\\outside", "C:\\private", "a/b", "A" * 32, "0" * 32):
            with self.subTest(selector=selector), self.assertRaises(ChatSessionNotFound):
                await chat.run(ChatRequest("q", selector), user_id="a")
        self.assertFalse(self.directory.exists())
        self.assertEqual(model.requests, [])
        result = await chat.run(ChatRequest("q"), user_id="../folder/用户")
        path, = self.directory.rglob("*.jsonl")
        self.assertEqual(path.name, result.session_id + ".jsonl")
        fake_id = "a" * 32
        renamed = path.with_name(fake_id + ".jsonl")
        path.rename(renamed)
        before = renamed.read_bytes()
        with self.assertRaises(SessionCorrupt):
            await chat.run(ChatRequest("new", fake_id), user_id="../folder/用户")
        self.assertEqual(renamed.read_bytes(), before)
        self.assertEqual(len(model.requests), 1)

    async def test_request_context_is_frozen_and_plugin_order_does_not_leak(self):
        supplied = {"user_id": "mallory", "prefs": {"labels": ["one"]}}
        request = ChatRequest("hello", metadata=supplied)
        supplied["prefs"]["labels"].append("late")
        seen = []

        async def bind(ctx):
            seen.append(ctx)
            return [Plugin("for-user", before_model=lambda _: ContextNote(ctx.user_id))]

        model = Model()
        base = Plugin("base", before_model=lambda _: SystemMessage("base"))
        request_only = Plugin("local", before_model=lambda _: ContextNote("once"))
        async with AgentRuntime(model, plugins=[base]) as agent:
            chat = ChatRuntime(agent, request_plugins=bind)
            result = await chat.run(request, user_id="alice", plugins=[request_only])
            await chat.run(ChatRequest("another"), user_id="bob")
        self.assertEqual(seen[0].user_id, "alice")
        self.assertEqual(seen[0].request_id, result.request_id)
        self.assertEqual(seen[0].session_id, result.session_id)
        self.assertEqual(seen[0].request.metadata["prefs"]["labels"], ("one",))
        with self.assertRaises(TypeError):
            seen[0].request.metadata["prefs"]["labels"] = ()
        with self.assertRaises(FrozenInstanceError):
            seen[0].user_id = "changed"
        self.assertEqual(model.requests, [
            (
                SystemMessage("base"), ContextNote("alice"),
                ContextNote("once"), UserMessage("hello"),
            ),
            (SystemMessage("base"), ContextNote("bob"), UserMessage("another")),
        ])
        async with chat.sessions.open("alice", result.session_id) as session:
            self.assertNotIn("mallory", repr(session.entries))
            self.assertNotIn("once", repr(session.entries))

    async def test_one_session_in_flight_other_conversations_are_independent(self):
        for root in (None, self.directory):
            with self.subTest(root=root):
                chat = ChatRuntime(AgentRuntime(Model()), sessions=ChatSessions(root))
                async with aclosing(chat.stream(ChatRequest("q"), user_id="a")) as stream:
                    started = await anext(stream)
                    same = ChatRequest("overlap", started.session_id)
                    with self.assertRaises(SessionConflict):
                        await chat.run(same, user_id="a")
                    other = await chat.run(ChatRequest("different"), user_id="b")
                    self.assertNotEqual(other.session_id, started.session_id)
                    final = await anext(stream)
                    # No extra anext() is required to release the session or its file lock.
                    self.assertIsInstance(final, ChatResponse)
                    self.assertEqual((await chat.run(same, user_id="a")).status, "completed")

    async def test_early_exit_releases_provider_plugins_and_file_before_return(self):
        log = []

        class Slow:
            async def stream(self, messages, tools):
                try:
                    yield TextChunk("draft")
                    raise AssertionError("provider must not be read again")
                finally:
                    log.append("provider")

        def setup(ctx):
            ctx.on(RunEnded, lambda event: log.append(event.status))
            ctx.on_close(lambda: log.append("cleanup"))

        plugin = Plugin("cleanup", setup=setup)
        chat = ChatRuntime(AgentRuntime(Slow()), sessions=ChatSessions(self.directory))
        source = chat.stream(ChatRequest("one"), user_id="a", plugins=[plugin])
        self.assertFalse(self.directory.exists())
        async with aclosing(source):
            start = await anext(source)
            self.assertIsInstance(await anext(source), TextDelta)
        self.assertEqual(log, ["cancelled", "provider", "cleanup"])
        async with chat.sessions.open("a", start.session_id) as session:
            self.assertEqual(session.turns[start.run_id].status, "cancelled")
            self.assertFalse(session.history)

    async def test_original_failure_is_propagated_after_partial_preview_without_success(self):
        error = FileNotFoundError("provider failed")

        class Broken:
            async def stream(self, messages, tools):
                yield TextChunk("draft")
                raise error

        chat = ChatRuntime(AgentRuntime(Broken()), sessions=ChatSessions(self.directory))
        events = []
        with self.assertRaises(FileNotFoundError) as caught:
            async for event in chat.stream(ChatRequest("q"), user_id="a"):
                events.append(event)
        self.assertIs(caught.exception, error)
        self.assertEqual([type(e) for e in events], [ChatStarted, TextDelta])
        async with chat.sessions.open("a", events[0].session_id) as session:
            self.assertFalse(session.history)
            self.assertEqual(session.turns[events[0].run_id].status, "failed")

    async def test_cancelled_plugin_factory_cannot_reach_model_even_if_it_swallows_cancel(self):
        model = Model()
        entered = asyncio.Event()
        seen = []

        async def factory(ctx):
            seen.append(ctx)
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return []

        chat = ChatRuntime(AgentRuntime(model), request_plugins=factory)
        task = asyncio.create_task(chat.run(ChatRequest("q"), user_id="a"))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(model.requests, [])
        async with chat.sessions.open("a", seen[0].session_id) as session:
            self.assertEqual(session.turns, {})

    async def test_overlapping_users_get_separate_hooks_and_cleanup(self):
        entered = asyncio.Event()
        active, released = set(), set()

        def bind(context):
            user = context.user_id

            def setup(ctx):
                active.add(user)
                ctx.on_close(lambda: released.add(user))
                ctx.before_model(lambda _: ContextNote(user))

            return [Plugin("identity", setup=setup)]

        class Overlap:
            async def complete(self, messages, tools):
                if len(active) == 2:
                    entered.set()
                await entered.wait()
                self_note, question = messages
                return Reply(f"{self_note.text}:{question.text}")

        chat = ChatRuntime(AgentRuntime(Overlap()), request_plugins=bind)
        alice, bob = await asyncio.wait_for(asyncio.gather(
            chat.run(ChatRequest("one"), user_id="a"),
            chat.run(ChatRequest("two"), user_id="b"),
        ), timeout=2)
        self.assertEqual((alice.reply, bob.reply), ("a:one", "b:two"))
        self.assertEqual(released, {"a", "b"})
        self.assertNotEqual(alice.session_id, bob.session_id)

    async def test_cancellation_during_generation_releases_file_and_records_no_reply(self):
        entered = asyncio.Event()
        seen = []

        class Waiting:
            async def complete(self, messages, tools):
                entered.set()
                await asyncio.Event().wait()

        chat = ChatRuntime(AgentRuntime(Waiting()), sessions=ChatSessions(self.directory))

        async def consume():
            async for event in chat.stream(ChatRequest("q"), user_id="alice"):
                seen.append(event)

        task = asyncio.create_task(consume())
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual([type(e) for e in seen], [ChatStarted])
        async with chat.sessions.open("alice", seen[0].session_id) as session:
            self.assertEqual(session.turns[seen[0].run_id].status, "cancelled")
            self.assertEqual(session.history, ())

    async def test_final_write_failure_is_not_projected_as_a_success(self):
        chat = ChatRuntime(AgentRuntime(Model()), sessions=ChatSessions(self.directory))
        seen = []
        with (
            patch("agent_runtime.session.log.os.fsync", side_effect=[None, None, OSError("disk")]),
            self.assertRaisesRegex(OSError, "disk"),
        ):
            async for event in chat.stream(ChatRequest("q"), user_id="alice"):
                seen.append(event)
        self.assertEqual([type(e) for e in seen], [ChatStarted])
        async with chat.sessions.open("alice", seen[0].session_id) as session:
            self.assertEqual(session.session_id, seen[0].session_id)

    async def test_existing_session_released_after_request_plugin_conflict(self):
        agent = AgentRuntime(Model(), plugins=[Plugin("base")])
        chat = ChatRuntime(agent)
        first = await chat.run(ChatRequest("first"), user_id="a")
        second = ChatRequest("second", first.session_id)
        with self.assertRaisesRegex(ValueError, "duplicate plugin"):
            await chat.run(second, user_id="a", plugins=[Plugin("base")])
        self.assertEqual((await chat.run(second, user_id="a")).reply, "ok")
        async with chat.sessions.open("a", first.session_id) as session:
            self.assertEqual(len(session.turns), 2)

    async def test_client_cannot_supply_identity_or_executable_context(self):
        for key in ("user_id", "plugins", "approve_tool", "system", "session"):
            with self.subTest(field=key), self.assertRaises(TypeError):
                ChatRequest("q", **{key: "untrusted"})
        with self.assertRaises(ValueError):
            ChatRequest("  ")
        with self.assertRaises(ValueError):
            ChatRequest("q", session_id="")
        with self.assertRaises(ValueError):
            ChatRequest("q", metadata={"not_json": [object()]})
        with self.assertRaises(ValueError):
            ChatResume("s", "r", " ")
        chat = ChatRuntime(AgentRuntime(Model()))
        with self.assertRaises(ValueError):
            await chat.run(ChatRequest("q"), user_id=" ")
        with self.assertRaises(TypeError):
            await chat.run({"prompt": "q"}, user_id="a")

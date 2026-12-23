"""An approval selector never grants authority to execute a tool."""
from contextlib import aclosing
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from agent_runtime import (
    AgentRuntime,
    ChatRequest,
    ChatResponse,
    ChatResume,
    ChatRuntime,
    ChatSessionNotFound,
    ChatSessions,
    ChatStarted,
    Plugin,
    Reply,
    SessionConflict,
    Tool,
    ToolApprovalRequested,
    ToolCall,
    ToolDenied,
    ToolPermission,
    ToolResult,
    ToolSpec,
    UserMessage,
)


class Propose:
    def __init__(self):
        self.calls = []

    async def complete(self, messages, tools):
        self.calls.append(messages)
        if isinstance(messages[-1], ToolResult):
            return Reply("recorded")
        return ToolCall("id1", "note", "exact text")


class ChatApprovalTests(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = tmp.name
        self.model = Propose()
        self.execute = AsyncMock(return_value="saved")
        self.tool = Tool(ToolSpec("note", "record"), self.execute, ToolPermission.REQUIRE_APPROVAL)
        self.plugin = Plugin("notes", (self.tool,))
        self.bind = Mock(return_value=[self.plugin])

    def chat(self, approve=None):
        return ChatRuntime(
            AgentRuntime(self.model, approve_tool=approve),
            sessions=ChatSessions(self.directory), request_plugins=self.bind,
        )

    async def test_reopen_resume_requires_host_decision_and_reuses_original_run(self):
        events = [e async for e in self.chat().stream(ChatRequest("note"), user_id="alice")]
        self.assertEqual([type(e) for e in events], [
            ChatStarted, ToolApprovalRequested, ChatResponse,
        ])
        first = events[-1]
        self.assertEqual(first.status, "waiting_approval")
        self.assertIsNone(first.reply)
        self.assertEqual(first.pending.call, events[1].call)
        resume = first.resume_request()
        self.assertEqual(resume, ChatResume(first.session_id, first.run_id, "id1"))
        paused_again = await self.chat().run(resume, user_id="alice")
        self.assertEqual(first.pending, paused_again.pending)
        self.execute.assert_not_awaited()
        self.assertEqual(len(self.model.calls), 1)
        approve = AsyncMock(return_value=True)
        resumed = self.chat(approve)
        result = await resumed.run(resume, user_id="alice")
        self.assertEqual(result.reply, "recorded")
        self.assertEqual(result.run_id, first.run_id)
        self.assertNotEqual(result.request_id, first.request_id)
        self.assertEqual(result.session_id, first.session_id)
        approve.assert_awaited_once_with(events[1])
        self.assertEqual(self.bind.call_args.args[0].request, resume)
        self.assertEqual(self.model.calls[1], (
            UserMessage("note"), first.pending.call, ToolResult("id1", "saved"),
        ))
        with self.assertRaises(SessionConflict):
            await resumed.run(resume, user_id="alice")
        self.execute.assert_awaited_once_with("exact text")
        self.assertEqual(len(self.model.calls), 2)

    async def test_foreign_or_mismatched_selectors_fail_before_plugin_resolution(self):
        first = await self.chat().run(ChatRequest("q"), user_id="alice")
        request = first.resume_request()
        approve = Mock(return_value=True)
        chat = self.chat(approve)
        with self.assertRaises(SessionConflict):
            await chat.run(ChatRequest("another", request.session_id), user_id="alice")
        for method in (chat.run, chat.reject):
            with self.assertRaises(ChatSessionNotFound):
                await method(request, user_id="bob")
            for key in ("call_id", "run_id"):
                forged = replace(request, **{key: "unrelated"})
                with self.assertRaises(SessionConflict):
                    await method(forged, user_id="alice")
        with self.assertRaises(TypeError):
            ChatResume(request.session_id, request.run_id, "id1", arguments={"text": "changed"})
        with self.assertRaises(TypeError):
            await chat.reject(ChatRequest("reject", request.session_id), user_id="alice")
        self.assertEqual(self.bind.call_count, 1)
        approve.assert_not_called()
        self.execute.assert_not_awaited()
        async with chat.sessions.open("alice", request.session_id) as session:
            self.assertEqual(session.pending, first.pending)

    async def test_reject_is_durable_without_model_tool_approval_or_plugins(self):
        paused = await self.chat().run(ChatRequest("q"), user_id="alice")
        request = paused.resume_request()
        approve = Mock(return_value=True)
        await self.chat(approve).reject(request, user_id="alice")
        with self.assertRaises(SessionConflict):
            await self.chat(approve).run(request, user_id="alice")
        async with self.chat().sessions.open("alice", paused.session_id) as session:
            self.assertIsNone(session.pending)
            self.assertEqual(session.turns[paused.run_id].status, "rejected")
        self.assertEqual(self.bind.call_count, 1)
        self.assertEqual(len(self.model.calls), 1)
        self.execute.assert_not_awaited()
        approve.assert_not_called()

    async def test_close_at_approval_preserves_proposal_and_current_policy_wins_on_resume(self):
        approve = Mock(return_value=True)
        chat = self.chat(approve)
        async with aclosing(chat.stream(ChatRequest("note"), user_id="alice")) as events:
            started = await anext(events)
            approval = await anext(events)
            self.assertIsInstance(approval, ToolApprovalRequested)
        selector = ChatResume(started.session_id, started.run_id, approval.call.call_id)
        guard = Plugin("deny", tool_policy=lambda _: ToolPermission.DENY)
        with self.assertRaises(ToolDenied):
            await chat.run(selector, user_id="alice", plugins=[guard])
        approve.assert_not_called()
        self.execute.assert_not_awaited()
        self.assertEqual(len(self.model.calls), 1)

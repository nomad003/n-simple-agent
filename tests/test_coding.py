"""End-to-end plugin checks with a scripted model and a private disposable workspace."""
import asyncio
import codecs
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from agent_runtime import (
    AgentRuntime,
    ChatRequest,
    ModelProtocolError,
    PendingApproval,
    Plugin,
    Reply,
    Session,
    SessionConflict,
    SystemMessage,
    ToolCall,
    ToolDenied,
    ToolPermission,
    ToolResult,
)
from apps.shared import Settings, open_host
from plugins.coding import DEFAULT_TOOLS, coding_plugin
from plugins.coding.files import MAX_BYTES, MAX_FILE, MAX_LINES

SHELL = "powershell" if sys.platform == "win32" else "bash"


class Script:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.inputs = []

    async def complete(self, messages, tools):
        self.inputs.append((messages, tools))
        return next(self.actions)


class CodingTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.base / "中文 work"
        self.root.mkdir()
        self.plugin = coding_plugin(self.root)
        self.path = self.root / "a.txt"

    async def call(self, name, **args):
        model = Script(ToolCall("test", name, arguments=args), Reply("done"))
        async with AgentRuntime(model, plugins=[self.plugin], approve_tool=lambda _: True) as agent:
            await agent.run("q")
        result = model.inputs[-1][0][-1]
        self.assertIsInstance(result, ToolResult)
        self.assertEqual(result.call_id, "test")
        return result.text

    async def test_exact_default_names_contracts_cwd_and_last_step(self):
        self.assertEqual(DEFAULT_TOOLS, ("read", SHELL, "edit", "write"))
        self.path.write_text("内容", encoding="utf-8")
        model = Script(ToolCall("id", "read", {"path": "a.txt"}), Reply("done"))
        async with AgentRuntime(model, plugins=[self.plugin], max_steps=2) as runtime:
            session = Session()
            await runtime.run("open", session=session)
        (messages, tools), (last, last_tools) = model.inputs
        self.assertEqual(tuple(s.name for s in tools), DEFAULT_TOOLS)
        self.assertEqual([set(s.json_schema()["properties"]) for s in tools], [
            {"path", "offset", "limit"}, {"command", "timeout"}, {"path", "edits"},
            {"path", "content"},
        ])
        self.assertIsInstance(messages[0], SystemMessage)
        self.assertIn(self.root.name, messages[0].text)
        self.assertIn(SHELL, messages[0].text)
        self.assertEqual(last_tools, ())
        self.assertEqual(last[-1], ToolResult("id", "内容"))
        self.assertFalse(any(isinstance(m, SystemMessage) for m in (*last, *session.history)))

    async def test_read_pages_utf8_bom_and_continuation_by_lines_and_bytes(self):
        self.path.write_bytes(codecs.BOM_UTF8 + "一\r\n二\r\n三".encode())
        first = await self.call("read", path=str(self.path), limit=1)
        self.assertTrue(first.startswith("一\r\n"))
        self.assertIn("offset=2", first)
        self.assertEqual(await self.call("read", path="./a.txt", offset=2), "二\r\n三")
        self.assertIn("beyond", await self.call("read", path="a.txt", offset=4))
        self.path.write_bytes(b"abc\n" * MAX_LINES + b"end")
        view = await self.call("read", path="a.txt", limit=3000)
        self.assertEqual(view.count("abc"), MAX_LINES)
        self.assertIn("offset=2001", view)
        self.assertNotIn("end", view)
        self.path.write_bytes(b"first\n" + b"y" * (MAX_BYTES + 2) + b"\nlast")
        self.assertIn("offset=2", await self.call("read", path="a.txt"))
        self.assertIn("50 KiB", await self.call("read", path="a.txt", offset=2))
        self.assertEqual(await self.call("read", path="a.txt", offset=3), "last")

    async def test_write_creates_parents_and_overwrites_text_only_after_explicit_approval(self):
        path = self.root / "sub" / "nested" / "a.txt"
        request = ToolCall("w", "write", {"path": "sub/nested/a.txt", "content": "测试\n"})
        model = Script(request, Reply("complete"))
        settings = Settings(session_dir=self.base / "sessions")
        async with open_host(settings, model=model, plugins=[self.plugin]) as host:
            pending = await host.chat.run(ChatRequest("q"), user_id="me")
            self.assertEqual(pending.status, "waiting_approval")
            self.assertFalse(path.parent.exists())
        redirected = coding_plugin(self.base)
        async with open_host(settings, model=model, plugins=[redirected]) as host:
            with self.assertRaises(SessionConflict):
                await host.approve("me", pending.resume_request())
        self.assertFalse((self.base / "sub").exists())
        async with open_host(settings, model=model, plugins=[coding_plugin(self.root)]) as host:
            result = await host.approve("me", pending.resume_request())
            self.assertEqual(result.reply, "complete")
            self.assertEqual(path.read_bytes(), "测试\n".encode())
            with self.assertRaises(SessionConflict):
                await host.approve("me", pending.resume_request())
        await self.call("write", path=str(path), content="replacement")
        self.assertEqual(path.read_bytes(), b"replacement")

    async def test_edits_batched_in_original_coordinates_preserve_bom_and_endings(self):
        self.path.write_bytes(codecs.BOM_UTF8 + b"alpha\r\nfoo[1]\r\nbeta\nlast\n")
        edits = [
            {"oldText": "beta", "newText": "ALPHA"},
            {"oldText": "\nfoo[1]\n", "newText": "\nB\n"},
            {"oldText": "alpha", "newText": "beta"},
        ]
        self.assertIn("succeeded", await self.call("edit", path="a.txt", edits=edits))
        self.assertEqual(self.path.read_bytes(), codecs.BOM_UTF8 + b"beta\r\nB\r\nALPHA\nlast\n")

    async def test_missing_duplicate_self_overlapping_or_overlapping_edits_are_all_or_nothing(self):
        data = b"first|aaa|second|second|last"
        self.path.write_bytes(data)
        for old in (("first", "absent"), ("second",), ("aa",), ("first", "rst|"), ("last", "last")):
            with self.subTest(old=old):
                msg = await self.call("edit", path="a.txt", edits=[
                    {"oldText": s, "newText": "changed"} for s in old
                ])
                self.assertIn("Error", msg)
                self.assertEqual(self.path.read_bytes(), data)
        self.assertEqual(list(self.root.iterdir()), [self.path])

    async def test_ordinary_io_and_encoding_errors_are_bounded_tool_feedback(self):
        self.assertIn("not found", await self.call("read", path="missing.txt"))
        for data in (b"\xffprivate", b"private\0data"):
            self.path.write_bytes(data)
            feedback = await self.call("read", path="a.txt")
            self.assertIn("Error:", feedback)
            self.assertNotIn("private", feedback)
        self.path.write_bytes(b"a" * (MAX_FILE + 1))
        edits = [{"oldText": "first", "newText": "test"}]
        self.assertIn("too large", await self.call("edit", path="a.txt", edits=edits))
        self.path.write_bytes(b"original")
        with patch("plugins.coding.files.os.replace", side_effect=OSError("sensitive detail")):
            outcome = await self.call("write", path="a.txt", content="new")
        self.assertEqual(outcome, "Error: OSError")
        self.assertEqual(self.path.read_bytes(), b"original")
        self.assertEqual(list(self.root.iterdir()), [self.path])

    async def test_protected_paths_and_parent_traversal_do_not_reach_approval(self):
        self.plugin = coding_plugin(self.root, protected=[self.root / "private-db"])
        for path in (
            "../outside", "a/../outside", "..\\outside", str(self.base / "outside"),
            ".git/config", "sub/.env", ".env.local", "providers.toml", ".agent/log.jsonl",
            "a.txt:stream", "NUL.txt", "sub/AUTH.json", "private-db", "private-db/session",
        ):
            with self.subTest(path=path), self.assertRaises(ToolDenied):
                model = Script(ToolCall("test", "write", {"path": path, "content": "x"}))
                async with AgentRuntime(model, plugins=[self.plugin]) as runtime:
                    await runtime.run("q", session=Session())
        self.assertEqual(list(self.root.iterdir()), [])

    async def test_redirected_parent_after_approval_request_cannot_escape_workspace(self):
        folder = self.root / "folder"
        folder.mkdir()
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "test").write_text("must stay private", encoding="utf-8")
        call = ToolCall("id", "write", {"path": "folder/test", "content": "changed"})
        async with open_host(Settings(), model=Script(call), plugins=[self.plugin]) as host:
            waiting = await host.chat.run(ChatRequest("q"), user_id="local")
            folder.rmdir()
            if sys.platform == "win32":
                import _winapi

                _winapi.CreateJunction(str(outside), str(folder))
            else:
                folder.symlink_to(outside, target_is_directory=True)
            with self.assertRaises(ToolDenied):
                await host.approve("local", waiting.resume_request())
        with self.assertRaises(ToolDenied):
            await self.call("read", path="folder/test")
        self.assertEqual((outside / "test").read_bytes(), b"must stay private")

    async def test_hardlinks_cannot_expose_external_data(self):
        outside = self.base / "private"
        outside.write_bytes(b"secret")
        os.link(outside, self.path)
        with self.assertRaises(ToolDenied):
            await self.call("read", path="a.txt")
        with self.assertRaises(ToolDenied):
            await self.call("write", path="a.txt", content="x")
        self.assertEqual(outside.read_bytes(), b"secret")

    async def test_unknown_or_malformed_args_are_rejected_before_any_tool_runs(self):
        for name, args in (
            ("read", {"path": "a", "offset": 0}), ("read", {"path": "a", "limit": False}),
            ("write", {"path": "a"}), ("edit", {"path": "a", "edits": []}),
            ("edit", {"path": "a", "edits": [{"oldText": "", "newText": "x"}]}),
            (SHELL, {"command": "pwd", "cwd": ".."}), (SHELL, {"command": "pwd", "timeout": 0}),
        ):
            with self.subTest(name=name), self.assertRaises(ModelProtocolError):
                await self.call(name, **args)
        self.assertEqual(list(self.root.iterdir()), [])

    async def test_a_host_can_tighten_policy_even_on_read(self):
        guard = Plugin("ask", tool_policy=lambda _: ToolPermission.REQUIRE_APPROVAL)
        model = Script(ToolCall("x", "read", {"path": "a.txt"}))
        async with AgentRuntime(model, plugins=[self.plugin, guard]) as runtime:
            pending = await runtime.run("read", session=Session())
        self.assertIsInstance(pending, PendingApproval)

    async def test_auto_approve_cannot_override_workspace_or_other_policy(self):
        local = coding_plugin(self.root, auto_approve=True)
        call = ToolCall("w", "write", {"path": "a.txt", "content": "new"})
        blocked = ToolCall("b", "write", {"path": "../outside", "content": "bad"})
        deny = Plugin("deny", tool_policy=lambda _: ToolPermission.DENY)
        ask = Plugin("ask", tool_policy=lambda _: ToolPermission.REQUIRE_APPROVAL)
        async with open_host(Settings(), plugins=[local], model=Script(blocked, call, call)) as h:
            with self.assertRaises(ToolDenied):
                await h.chat.run(ChatRequest("outside"), user_id="local")
            with self.assertRaises(ToolDenied):
                await h.chat.run(ChatRequest("deny"), user_id="local", plugins=[deny])
            pending = await h.chat.run(ChatRequest("ask"), user_id="local", plugins=[ask])
            self.assertEqual(pending.status, "waiting_approval")
        self.assertFalse(self.path.exists())
        self.assertFalse((self.base / "outside").exists())

    async def test_auto_approve_neither_consumes_saved_proposals_nor_grants_memory_writes(self):
        settings = Settings(
            session_dir=self.base / "sessions", memory_db=self.base / "memory.sqlite3",
            memory_writes=True,
        )
        call = ToolCall("w", "write", {"path": "a.txt", "content": "new"})
        async with open_host(settings, plugins=[self.plugin], model=Script(call)) as host:
            first = await host.chat.run(ChatRequest("before"), user_id="local")
        local = coding_plugin(self.root, auto_approve=True)
        save = ToolCall("s", "memory_save", {"key": "demo", "value": "new"})
        async with open_host(settings, plugins=[local], model=Script(save)) as host:
            resumed = await host.chat.run(first.resume_request(), user_id="local")
            self.assertEqual(resumed.pending, first.pending)
            self.assertFalse(self.path.exists())
            pending = await host.chat.run(ChatRequest("remember"), user_id="local")
            self.assertEqual(pending.pending.call, save)

    async def test_competing_edit_requests_are_serialized(self):
        self.path.write_bytes(b"old")
        edits = [{"oldText": "old", "newText": "new"}]
        results = await asyncio.gather(*(
            self.call("edit", path="a.txt", edits=edits) for _ in range(2)
        ))
        self.assertEqual(sum("succeeded" in result for result in results), 1)
        self.assertEqual(self.path.read_bytes(), b"new")


class SelectionTests(TestCase):
    def test_auto_approve_requires_an_explicit_boolean(self):
        with self.assertRaises(TypeError):
            coding_plugin(Path.cwd(), auto_approve="false")

    def test_duplicate_and_unknown_tool_names_are_not_silently_ignored(self):
        for tools in (("read", "read"), ("made_up",)):
            with self.assertRaises(ValueError):
                coding_plugin(Path.cwd(), tools=tools)

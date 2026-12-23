"""Progressive skill discovery through public plugin, context and tool contracts."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from agent_runtime import (
    AgentRuntime,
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
    ToolCall,
    ToolDenied,
    ToolPermission,
    ToolResult,
    UserMessage,
)
from plugins.skills import SkillCatalog, SkillError, SkillInfo, skills_plugin


def document(name, description="Describe a project", body="## Instructions\nPrivate body"):
    return f"---\nname: {name}\ndescription: {description}\n---\n{body}"


def write(root, folder, text):
    path = root / folder / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


class CatalogTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_explicit_roots_sorted_nested_metadata_and_disabled_skills(self):
        write(self.root, "one/group/z", document("zeta", "'Release: notes'"))
        write(self.root, "two/alpha", "\ufeff---\r\nname: \"alpha\"\r\ndescription: >-\r\n"
              "  输出\r\n  周报\r\nmetadata:\r\n  author: host\r\n---\r\n正文")
        write(self.root, "one/.hidden", document("hidden"))
        write(self.root, "one/manual", "---\nname: manual\ndescription: manual only\n"
              "disable-model-invocation: true\n---\nsecret")
        catalog = SkillCatalog(self.root / "one", self.root / "two")
        self.assertEqual(catalog.skills, (
            SkillInfo("alpha", "输出 周报"), SkillInfo("zeta", "Release: notes"),
        ))
        self.assertIn("正文", catalog.load("alpha"))
        for name in ("manual", "hidden", "../other", "zeta/SKILL.md", str(self.root)):
            with self.subTest(name=name), self.assertRaises(SkillError):
                catalog.load(name)

    def test_body_is_not_decoded_during_discovery(self):
        path = write(self.root, "example", document("demo"))
        with path.open("ab") as file:
            file.write(b"\xff")
        catalog = SkillCatalog(self.root)
        self.assertEqual(catalog.skills[0].name, "demo")
        with self.assertRaises(SkillError):
            catalog.load("demo")
        # No stale instruction cache. A later explicit read sees the current body.
        write(self.root, "example", document("demo", body="fresh instructions"))
        self.assertEqual(catalog.load("demo"), document("demo", body="fresh instructions"))

    def test_name_collisions_and_malformed_headers_are_rejected(self):
        invalid = [
            "missing header", "---\nname: demo\n---\nx", "---\nname: demo\ndescription: x",
            document("Not-Valid"), document("bad--name"), document("x" * 65),
            document("demo", " "), document("demo", "d" * 1025),
            document("demo", "x\nname: another"), document("demo", "x\n" + "#" * 8192),
            document("demo", "x\ndisable-model-invocation: maybe"),
        ]
        for text in invalid:
            with self.subTest(header=text[:64]), self.assertRaises(SkillError):
                write(self.root, "one", text)
                SkillCatalog(self.root)
        write(self.root, "one", document("same"))
        write(self.root, "two", document("same"))
        with self.assertRaisesRegex(SkillError, "duplicate skill"):
            SkillCatalog(self.root)

    def test_load_revalidates_metadata_and_rejects_empty_oversized_or_missing_files(self):
        path = write(self.root, "demo", document("demo"))
        catalog = SkillCatalog(self.root)
        for text in (
            document("other"), document("demo", description="changed"),
            document("demo", body="  "), document("demo", body="z" * 131072),
        ):
            with self.subTest(text=text[:64]), self.assertRaises(SkillError):
                write(self.root, "demo", text)
                catalog.load("demo")
        path.unlink()
        with self.assertRaises(SkillError):
            catalog.load("demo")

    def test_directory_links_are_ignored_and_a_replaced_directory_cannot_be_loaded(self):
        root = self.root / "trusted"
        nested = write(root, "demo", document("demo"))
        catalog = SkillCatalog(root)
        outside = write(self.root, "outside", document("demo", body="outside"))
        nested.parent.rename(self.root / "original")
        if sys.platform == "win32":
            # Windows permits directory junctions without the symlink privilege.
            import _winapi

            _winapi.CreateJunction(str(outside.parent), str(nested.parent))
        else:
            nested.parent.symlink_to(outside.parent, target_is_directory=True)
            (root / "SKILL.md").symlink_to(outside)
        self.assertEqual(SkillCatalog(root).skills, ())
        with self.assertRaises(SkillError):
            catalog.load("demo")


class SkillPluginTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.contents = document("report", "Write project reports", "# Only after selection")
        write(self.root, "report", self.contents)
        write(self.root, "other", document("other", body="not selected"))
        self.catalog = SkillCatalog(self.root)
        self.plugin = skills_plugin(self.catalog)
        self.call = ToolCall("c1", "load_skill", arguments={"name": "report"})

    async def test_catalog_only_then_load_exactly_one_document_through_the_loop(self):
        requests = []
        call = self.call

        class Model:
            async def complete(self, messages, tools):
                requests.append((messages, tools))
                return call if len(requests) == 1 else Reply("done")

        session = Session()
        runtime = AgentRuntime(Model(), plugins=[self.plugin], max_steps=2)
        with patch.object(self.catalog, "load", wraps=self.catalog.load) as load:
            self.assertEqual(runtime.tool_specs()[0].name, "load_skill")
            load.assert_not_called()
            self.assertEqual(await runtime.run("write", session=session), Reply("done"))
            load.assert_called_once_with("report")
        (first, specs), (second, last_tools) = requests
        self.assertIsInstance(first[0], ContextNote)
        self.assertIn("report: Write project reports", first[0].text)
        self.assertNotIn(str(self.root), repr(first))
        self.assertNotIn("Only after selection", repr((first, specs)))
        self.assertNotIn("not selected", repr(requests))
        self.assertEqual(last_tools, ())
        self.assertEqual(second, (UserMessage("write"), call, ToolResult("c1", self.contents)))
        self.assertEqual(session.history, (*second, Reply("done")))

    async def test_closing_at_call_skips_the_document_and_unmount_removes_the_tool(self):
        runtime = AgentRuntime(Script(self.call, Reply("ok")))
        with patch.object(self.catalog, "load", wraps=self.catalog.load) as load:
            async with runtime.mount(self.plugin):
                stream = runtime.stream("report")
                try:
                    await anext(stream)
                    await anext(stream)
                    self.assertEqual((await anext(stream)).message, self.call)
                finally:
                    await stream.aclose()
            self.assertEqual(runtime.tool_specs(), ())
            self.assertEqual(await runtime.run("hello"), Reply("ok"))
            load.assert_not_called()

    async def test_approval_cannot_resume_against_a_different_catalog(self):
        ask = Plugin("ask", tool_policy=lambda _: ToolPermission.REQUIRE_APPROVAL)
        session = Session()
        runtime = AgentRuntime(Script(self.call), plugins=[self.plugin, ask])
        pending = await runtime.run("q", session=session)
        self.assertIsInstance(pending, PendingApproval)
        alternate = self.root / "other-root"
        write(alternate, "report", self.contents)
        write(alternate, "other", document("other"))
        another = skills_plugin(SkillCatalog(alternate))
        reviewer = AgentRuntime(Script(), plugins=[another], approve_tool=lambda _: True)
        with self.assertRaises(SessionConflict):
            await reviewer.run(pending, session=session)
        self.assertEqual(session.pending, pending)

    async def test_denial_or_unknown_name_prevents_file_read(self):
        model = Script(self.call, ToolCall("c2", "load_skill", arguments={"name": "../report"}))
        deny = Plugin("guard", tool_policy=lambda _: ToolPermission.DENY)
        with patch.object(self.catalog, "load", wraps=self.catalog.load) as load:
            runtime = AgentRuntime(model, plugins=[self.plugin])
            with self.assertRaises(ToolDenied):
                await runtime.run("q", plugins=[deny])
            with self.assertRaises(ModelProtocolError):
                await runtime.run("q")
            load.assert_not_called()

    async def test_catalog_is_optional_and_never_advertised_when_tools_are_unavailable(self):
        empty = self.root / "empty"
        empty.mkdir()
        self.assertEqual(skills_plugin(SkillCatalog(empty)).tools, ())
        model = Script(Reply("one"), Reply("two"))
        await AgentRuntime(model, max_steps=1, plugins=[self.plugin]).run("q")
        self.assertEqual(model.inputs[0], (UserMessage("q"),))
        spec = self.plugin.tools[0].spec
        counter = ContextBudget(1000)
        size = counter.measure(spec) + counter.measure(UserMessage("q"))
        runtime = AgentRuntime(model, context=ContextBuilder(ContextBudget(size)))
        events = [e async for e in runtime.stream("q", plugins=[self.plugin])]
        report = next(e for e in events if isinstance(e, ContextPrepared))
        self.assertEqual(report.dropped_notes, 1)
        self.assertEqual(model.inputs[1], (UserMessage("q"),))


class Script:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.inputs = []

    async def complete(self, messages, tools):
        self.inputs.append(messages)
        return next(self.actions)

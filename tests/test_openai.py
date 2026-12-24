"""Offline integration tests for the optional Chat Completions adapter."""
import json
from contextlib import aclosing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, SkipTest
from unittest.mock import AsyncMock, patch

try:
    import httpx
    import httpx_sse  # noqa: F401 - check the optional extra before importing the adapter
except ModuleNotFoundError as exc:
    if exc.name not in {"httpx", "httpx_sse"}:
        raise
    raise SkipTest("install .[openai] to run HTTP adapter tests") from exc

from agent_runtime import (
    AgentRuntime,
    ChatRequest,
    ContextBudget,
    ContextBuilder,
    ContextNote,
    ContextPrepared,
    MessageAdded,
    ModelProtocolError,
    PendingApproval,
    Plugin,
    Reply,
    Session,
    SystemMessage,
    TextDelta,
    Tool,
    ToolApprovalRequested,
    ToolPermission,
    ToolSpec,
)
from agent_runtime.providers.openai import OpenAIChatModel
from apps.shared import Settings, open_host
from apps.shared.wire import error_code
from plugins.coding import DEFAULT_TOOLS, coding_plugin
from plugins.memory import MemoryStore, memory_plugin
from plugins.skills import SkillCatalog, skills_plugin


def sse(payload):
    data = json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\r\n\r\n".encode()


def choice(delta, finish=None):
    return sse({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


def tool_delta(arguments, **fields):
    function = {"arguments": arguments}
    if "name" in fields:
        function["name"] = fields.pop("name")
    return choice({"tool_calls": [{"function": function, "index": 0, **fields}]})


DONE = b"data: [DONE]\r\n\r\n"


class Wire(httpx.AsyncByteStream):
    def __init__(self, body):
        self.body = body
        self.closed = False

    async def __aiter__(self):
        # Split UTF-8, JSON and event separators across network reads.
        for offset in range(0, len(self.body), 2):
            yield self.body[offset:offset + 2]

    async def aclose(self):
        self.closed = True


class OpenAIChatTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.responses = []
        self.client = httpx.AsyncClient(
            base_url="https://example.invalid/v1",
            transport=httpx.MockTransport(self.handle),
        )
        self.addAsyncCleanup(self.client.aclose)
        self.execute = AsyncMock(return_value="6")
        self.tool = Tool(ToolSpec("length", "count"), self.execute)
        self.runtime = AgentRuntime(
            OpenAIChatModel(self.client, "demo"),
            plugins=[Plugin("counter", tools=(self.tool,))],
            max_steps=2,
        )

    def handle(self, request):
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url), "https://example.invalid/v1/chat/completions")
        self.assertEqual(request.headers["Accept"], "text/event-stream")
        self.requests.append(json.loads(request.content))
        return self.responses.pop(0)

    def enqueue(self, *parts):
        wire = Wire(b"".join(parts))
        self.responses.append(httpx.Response(
            200, headers={"Content-Type": "text/event-stream; charset=utf-8"}, stream=wire,
        ))
        return wire

    async def test_host_configures_reuses_and_closes_the_client_even_on_provider_failure(self):
        settings = Settings(
            model="test-model", api_key="example-key", api_base="https://example.invalid/v1",
            timeout=9,
        )
        self.enqueue(choice({"content": "reply"}, "stop"), DONE)
        self.responses.append(httpx.Response(200, headers={"Content-Type": "text/plain"}))
        clients = []
        client_type = httpx.AsyncClient

        def handle(request):
            self.assertEqual(request.headers["Authorization"], "Bearer example-key")
            self.assertEqual(request.extensions["timeout"]["read"], 9)
            return self.handle(request)

        def create_client(**kwargs):
            client = client_type(transport=httpx.MockTransport(handle), **kwargs)
            clients.append(client)
            return client

        with (
            patch.object(httpx, "AsyncClient", side_effect=create_client),
            self.assertRaises(httpx.HTTPError) as failed,
        ):
            async with open_host(settings) as host:
                first = await host.chat.run(ChatRequest("question"), user_id="owner")
                self.assertEqual(first.reply, "reply")
                self.assertFalse(clients[0].is_closed)
                await host.chat.run(ChatRequest("error"), user_id="owner")
        self.assertEqual(error_code(failed.exception), (502, "model_unavailable"))
        self.assertEqual(error_code(httpx.ReadTimeout("private URL")), (504, "timeout"))
        self.assertEqual(len(clients), 1)
        self.assertTrue(clients[0].is_closed)
        self.assertEqual([r["model"] for r in self.requests], ["test-model"] * 2)

    async def test_file_profile_routes_only_the_model_id_and_uses_the_matching_key(self):
        with TemporaryDirectory() as directory:
            project = Path(directory) / "agent.toml"
            private = Path(directory) / "accounts.toml"
            project.write_text('[llm]\nprovider="custom"\nmodel="chosen-id"', encoding="utf-8")
            private.write_text(
                '[providers.custom]\napi="openai-chat-completions"\n'
                'api_base="https://example.invalid/v1"\napi_key="independent-key"',
                encoding="utf-8",
            )
            settings = Settings.load(project, env={"AGENT_PROVIDERS_FILE": str(private)})

        self.enqueue(choice({"content": "ok"}, "stop"), DONE)
        client_type = httpx.AsyncClient

        def handle(request):
            self.assertEqual(request.headers["Authorization"], "Bearer independent-key")
            self.assertNotIn(b"independent-key", request.content)
            return self.handle(request)

        def create_client(**kwargs):
            return client_type(transport=httpx.MockTransport(handle), **kwargs)

        with patch.object(httpx, "AsyncClient", side_effect=create_client):
            async with open_host(settings) as host:
                result = await host.chat.run(ChatRequest("q"), user_id="local")
        self.assertEqual(result.reply, "ok")
        self.assertEqual(self.requests[0]["model"], "chosen-id")
        self.assertNotIn("provider", self.requests[0])

    async def test_local_coding_schemas_and_read_result_reach_the_provider(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.txt").write_text("first\nsecond", encoding="utf-8")
            self.enqueue(
                tool_delta('{"path":"sample.txt",', id="c1", name="read"),
                tool_delta('"offset":2}'), choice({}, "tool_calls"), DONE,
            )
            self.enqueue(choice({"content": "done"}, "stop"), DONE)
            model = OpenAIChatModel(self.client, "demo")
            async with open_host(Settings(), model=model, plugins=[coding_plugin(root)]) as host:
                result = await host.chat.run(ChatRequest("q"), user_id="local")
        self.assertEqual(result.reply, "done")
        first, second = self.requests
        self.assertFalse(first["parallel_tool_calls"])
        specs = {t["function"]["name"]: t["function"]["parameters"] for t in first["tools"]}
        self.assertEqual(tuple(specs), DEFAULT_TOOLS)
        self.assertFalse(specs["edit"]["properties"]["edits"]["items"]["additionalProperties"])
        self.assertEqual(first["messages"][0]["role"], "system")
        self.assertEqual(second["messages"][-1], {
            "role": "tool", "tool_call_id": "c1", "content": "second",
        })

    async def test_tool_assembly_and_second_request_use_only_committed_history(self):
        first = self.enqueue(
            b": heartbeat\r\n\r\n",
            choice({"role": "assistant", "content": None}),
            tool_delta('{"arg', id="id1", type="function", name="len"),
            tool_delta('ument":"你好，', name="gth"),
            tool_delta('世界！"}'),
            choice({}, "tool_calls"),
            DONE,
        )
        second = self.enqueue(
            choice({"content": "字符数："}), choice({"content": "6"}, "stop"),
            sse({"choices": [], "usage": {"total_tokens": 7}}), DONE,
        )
        events = [e async for e in self.runtime.stream("count")]
        self.assertEqual([e.text for e in events if isinstance(e, TextDelta)], ["字符数：", "6"])
        self.assertIsInstance(events[-2], MessageAdded)
        self.assertEqual(events[-2].message, Reply("字符数：6"))
        self.assertEqual(events[-1].status, "completed")
        self.execute.assert_awaited_once_with("你好，世界！")
        a, b = self.requests
        self.assertTrue(a["stream"])
        self.assertEqual(a["model"], "demo")
        self.assertFalse(a["parallel_tool_calls"])
        self.assertEqual(a["tools"][0]["function"]["name"], "length")
        self.assertNotIn("tools", b)
        self.assertNotIn("parallel_tool_calls", b)
        user, assistant, result = b["messages"]
        self.assertEqual(user, {"role": "user", "content": "count"})
        call = assistant["tool_calls"][0]
        self.assertEqual(call["id"], "id1")
        self.assertEqual(call["function"]["name"], "length")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"argument": "你好，世界！"})
        self.assertEqual(result, {"role": "tool", "tool_call_id": "id1", "content": "6"})
        self.assertTrue(first.closed and second.closed)
        self.assertFalse(self.client.is_closed)

    async def test_structured_tool_round_trips_schema_arguments_and_host_approval(self):
        spec = ToolSpec("count", "count items", parameters={
            "type": "object",
            "properties": {
                "names": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer", "minimum": 1},
            },
            "required": ["names", "limit"],
        })
        tool = Tool(spec, self.execute, ToolPermission.REQUIRE_APPROVAL)
        approve = AsyncMock(return_value=True)
        runtime = AgentRuntime(
            OpenAIChatModel(self.client, "demo"), plugins=[Plugin("counter", (tool,))],
            approve_tool=approve,
        )
        self.enqueue(
            tool_delta('{"names":["甲",', name="count", id="c1"),
            tool_delta('"乙"],"limit":2}'), choice({}, "tool_calls"), DONE,
        )
        self.enqueue(choice({"content": "done"}, "stop"), DONE)
        self.assertEqual(await runtime.run("q"), Reply("done"))
        self.assertEqual(self.requests[0]["tools"][0]["function"]["parameters"], spec.json_schema())
        request = approve.await_args.args[0]
        self.assertIsInstance(request, ToolApprovalRequested)
        expected = {"names": ["甲", "乙"], "limit": 2}
        self.assertEqual(request.call.arguments_dict(), expected)
        self.execute.assert_awaited_once_with(request.call.arguments)
        call = self.requests[1]["messages"][1]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), expected)

    async def test_session_resume_sends_a_paired_call_and_never_repeats_the_proposal(self):
        session = Session()
        tool = Tool(self.tool.spec, self.execute, ToolPermission.REQUIRE_APPROVAL)
        plugin = Plugin("approval", tools=(tool,))
        model = OpenAIChatModel(self.client, "demo")
        self.enqueue(choice({"content": "previous"}, "stop"), DONE)
        self.enqueue(
            tool_delta('{"argument":"abc"}', name="length", id="id1"),
            choice({}, "tool_calls"), DONE,
        )
        self.enqueue(choice({"content": "done"}, "stop"), DONE)
        runtime = AgentRuntime(model, plugins=[plugin], max_steps=2)
        await runtime.run("first", session=session)
        pending = await runtime.run("second", session=session)
        self.assertIsInstance(pending, PendingApproval)
        self.execute.assert_not_awaited()
        resumed = AgentRuntime(model, plugins=[plugin], approve_tool=lambda _: True)
        self.assertEqual(await resumed.run(pending, session=session), Reply("done"))
        self.assertEqual(len(self.requests), 3)
        final = self.requests[-1]
        self.assertNotIn("tools", final)
        self.assertEqual([m["role"] for m in final["messages"]], [
            "user", "assistant", "user", "assistant", "tool",
        ])
        self.assertEqual(final["messages"][-1]["tool_call_id"], "id1")
        self.execute.assert_awaited_once_with("abc")

    async def test_before_model_system_messages_are_wire_only_and_step_local(self):
        self.enqueue(
            tool_delta('{"argument":"abc"}', name="length", id="id1"),
            choice({}, "tool_calls"), DONE,
        )
        self.enqueue(choice({"content": "done"}, "stop"), DONE)
        plugin = Plugin("context", before_model=lambda ctx: SystemMessage(f"step {ctx.step}"))
        events = [e async for e in self.runtime.stream("q", plugins=[plugin])]
        self.assertEqual(self.requests[0]["messages"], [
            {"role": "system", "content": "step 1"}, {"role": "user", "content": "q"},
        ])
        messages = self.requests[1]["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "step 2"})
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "tool"])
        self.assertFalse(any(
            isinstance(e, MessageAdded) and isinstance(e.message, SystemMessage) for e in events
        ))

    async def test_context_notes_and_summaries_are_not_system_instructions(self):
        session = Session()
        self.enqueue(choice({"content": "x" * 2000}, "stop"), DONE)
        await self.runtime.run("earlier", session=session)
        self.enqueue(choice({"content": "answer"}, "stop"), DONE)
        reference = ContextNote("retrieved text")
        runtime = AgentRuntime(
            OpenAIChatModel(self.client, "demo"),
            context=ContextBuilder(
                ContextBudget(200), system=(SystemMessage("trusted"),),
                summarize=lambda *_: "earlier content",
            ),
            plugins=[Plugin("memory", before_model=lambda _: reference)],
        )
        events = [e async for e in runtime.stream("question", session=session)]
        report = next(e for e in events if isinstance(e, ContextPrepared))
        self.assertEqual(report.dropped_turns, 1)
        self.assertGreater(report.summary_tokens, 0)
        system, summary, note, user = self.requests[-1]["messages"]
        self.assertEqual(system, {"role": "system", "content": "trusted"})
        self.assertEqual(summary["role"], "user")
        self.assertIn("earlier content", summary["content"])
        self.assertEqual(note, {"role": "user", "content": reference.render()})
        self.assertEqual(user, {"role": "user", "content": "question"})
        self.assertEqual(session.history[1].text, "x" * 2000)

    async def test_skill_and_memory_use_the_existing_wire_roles_without_granting_tools(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            skill = root / "SKILL.md"
            skill.write_text(
                "---\nname: report\ndescription: Create status reports\n"
                "allowed-tools: privileged\n---\n# Selected instructions",
                encoding="utf-8",
            )
            store = MemoryStore(root / "memory.sqlite3")
            await store.remember("user", "project", "Oriole")
            plugins = [skills_plugin(SkillCatalog(root)), memory_plugin(store, user_id="user")]
            model = OpenAIChatModel(self.client, "demo")
            self.enqueue(
                tool_delta('{"name":"report"}', id="load-1", name="load_skill"),
                choice({}, "tool_calls"), DONE,
            )
            self.enqueue(choice({"content": "done"}, "stop"), DONE)
            agent = AgentRuntime(model, plugins=plugins, max_steps=2)
            self.assertEqual(await agent.run("project report"), Reply("done"))
            first, second = self.requests
            self.assertEqual([t["function"]["name"] for t in first["tools"]], ["load_skill"])
            self.assertNotIn("Selected instructions", repr(first))
            self.assertNotIn("privileged", repr(first))
            self.assertIn("Create status reports", repr(first))
            self.assertIn("Oriole", repr(first))
            self.assertNotIn("tools", second)
            self.assertNotIn("system", [m["role"] for m in first["messages"] + second["messages"]])
            self.assertEqual(second["messages"][-1]["role"], "tool")
            self.assertIn("Selected instructions", second["messages"][-1]["content"])

    async def test_broken_protocol_never_executes_tool_or_returns_a_draft(self):
        call = tool_delta('{"argument":"abc"}', name="length", id="id1")
        finish = choice({}, "tool_calls")
        for parts in (
            (call, finish),  # Connection ended before the SSE terminator.
            (call, DONE),
            (call, choice({}, "stop"), DONE),
            (call, tool_delta("", index=1, id="id2"), finish, DONE),
            (call, finish, sse({"error": {"message": "failure"}}), DONE),
            (tool_delta('{"argument":', name="length", id="c"), finish, DONE),
            (tool_delta('{"argument":1}', name="length", id="c"), finish, DONE),
            (tool_delta('{"argument":"a","argument":"b"}', name="length", id="c"), finish, DONE),
            (tool_delta('{"argument":"a","extra":1}', name="length", id="c"), finish, DONE),
            (choice({"content": "draft"}, "length"), DONE),
            (choice({"content": "draft"}, "stop"), choice({"content": "late"}), DONE),
            (b"data: malformed\n\n", DONE),
        ):
            with self.subTest(parts=parts):
                wire = self.enqueue(*parts)
                with self.assertRaises(ModelProtocolError):
                    await self.runtime.run("q")
                self.assertTrue(wire.closed)
                self.execute.assert_not_awaited()

    async def test_http_errors_propagate_without_automatic_retries(self):
        self.responses.append(httpx.Response(429))
        with self.assertRaises(httpx.HTTPStatusError) as caught:
            await self.runtime.run("q")
        self.assertEqual(caught.exception.response.status_code, 429)
        self.assertEqual(len(self.requests), 1)

    async def test_early_close_releases_http_stream_but_not_host_client(self):
        wire = self.enqueue(choice({"content": "hi"}), choice({}, "stop"), DONE)
        async with aclosing(self.runtime.stream("q")) as stream:
            async for event in stream:
                if isinstance(event, TextDelta):
                    self.assertFalse(wire.closed)
                    break
        self.assertTrue(wire.closed)
        self.assertFalse(self.client.is_closed)

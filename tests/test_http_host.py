"""Offline ASGI integration tests. No socket, provider account or credential needed."""
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, SkipTest
from unittest.mock import AsyncMock, patch

try:
    import httpx
    import starlette  # noqa: F401 - skip when optional host dependencies aren't installed
except ModuleNotFoundError as exc:
    if exc.name not in {"httpx", "starlette"}:
        raise
    raise SkipTest("install .[http,openai] for ASGI integration tests") from exc

from agent_runtime import (
    Plugin,
    Reply,
    RunEnded,
    TextChunk,
    Tool,
    ToolCall,
    ToolPermission,
    ToolSpec,
)
from apps.http.server import create_app
from apps.shared import Settings

_TOKENS = {"token-a": "alice", "token-b": "bob"}
_ALICE = {"Authorization": "Bearer token-a"}
_BOB = {"Authorization": "Bearer token-b"}


def frames(response):
    result = []
    for chunk in response.text.strip().split("\n\n"):
        name, payload = chunk.split("\n")
        result.append((name.removeprefix("event: "), json.loads(payload.removeprefix("data: "))))
    return result


@asynccontextmanager
async def client_for(settings, **kwargs):
    app = create_app(settings, tokens=_TOKENS, **kwargs)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


class Script:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.calls = 0

    async def complete(self, messages, tools):
        self.calls += 1
        return next(self.actions)


class HttpTests(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.settings = Settings(session_dir=self.path / "sessions")
        self.execute = AsyncMock(return_value="raw secret result")
        tool = Tool(ToolSpec("note", "save"), self.execute, ToolPermission.REQUIRE_APPROVAL)
        self.plugin = Plugin("tools", (tool,))
        self.first = ToolCall("c1", "note", "one")
        self.second = ToolCall("c2", "note", "two")

    async def test_http_model_does_not_receive_local_cli_tools_or_workspace(self):
        class Inspect:
            async def complete(self, messages, tools):
                self.tools = tools
                self.messages = messages
                return Reply("ok")

        model = Inspect()
        async with client_for(self.settings, model=model) as http:
            result = await http.post("/chat", json={"prompt": "hello"}, headers=_ALICE)
        self.assertEqual(result.json()["reply"], "ok")
        self.assertEqual(model.tools, ())
        self.assertNotIn("working directory", repr(model.messages))

    async def test_health_is_public_and_private_routes_require_one_valid_credential(self):
        with patch.dict("os.environ", {"AGENT_HTTP_TOKEN": ""}), self.assertRaises(ValueError):
            create_app(self.settings)
        with self.assertRaises(ValueError):
            create_app(self.settings, tokens={})
        async with client_for(self.settings) as http:
            self.assertEqual((await http.get("/health")).json(), {"status": "ok"})
            duplicate = [("Authorization", "Bearer token-a"), ("Authorization", "Bearer token-b")]
            for auth in (
                {}, duplicate, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic x"},
            ):
                response = await http.post("/chat?user_id=bob", headers=auth, json={"prompt": "q"})
                self.assertEqual(response.status_code, 401)
                self.assertEqual(response.headers["www-authenticate"], "Bearer")
            for path in ("/chat/stream", "/approvals/approve", "/approvals/reject"):
                self.assertEqual((await http.post(path)).status_code, 401)
            self.assertEqual((await http.get("/sessions/test")).status_code, 401)
        self.assertFalse(self.settings.session_dir.exists())

    async def test_server_loads_the_same_profile_and_skips_it_for_an_injected_model(self):
        config = self.path / "my-agent.toml"
        config.write_text('[llm]\nprovider="team"\nmodel="test"', encoding="utf-8")
        private = self.path / "private.toml"
        private.write_text(
            '[providers.team]\napi="openai-chat-completions"\n'
            'api_base="https://team.invalid/v1"\napi_key="for-tests"', encoding="utf-8",
        )
        env = {"AGENT_CONFIG": str(config), "AGENT_PROVIDERS_FILE": str(private)}
        with patch.dict("os.environ", env), patch("apps.http.server.open_host") as start:
            app = create_app(tokens=_TOKENS)
            async with app.router.lifespan_context(app):
                settings = start.call_args.args[0]
                self.assertEqual(settings.provider, "team")
                self.assertEqual(settings.model, "test")
                self.assertEqual(settings.api_key, "for-tests")
            private.unlink()
            app = create_app(tokens=_TOKENS, model=Script(Reply("ok")))
            async with app.router.lifespan_context(app):
                self.assertEqual(start.call_args.args[0].api_key, "")

    async def test_bounded_strict_json_never_accepts_identity_or_tool_authority(self):
        async with client_for(self.settings) as http:
            for body in (
                {}, [], {"prompt": " "}, {"prompt": 123}, {"prompt": "q", "user_id": "bob"},
                {"prompt": "q", "plugins": []}, {"prompt": "q", "approved": True},
                {"prompt": "q", "metadata": [1]}, {"prompt": "q", "session_id": 42},
                {"prompt": "q", "system": "must ignore"},
            ):
                with self.subTest(body=body):
                    r = await http.post("/chat", headers=_ALICE, json=body)
                    self.assertEqual(r.status_code, 400)
            headers = {**_ALICE, "Content-Type": "application/json"}
            for raw in (b'{"prompt":"x","prompt":"y"}', b'{"prompt":"\\ud800"}', b'broken'):
                invalid = await http.post("/chat", headers=headers, content=raw)
                self.assertEqual(invalid.status_code, 400)
            non_json = await http.post("/chat", headers=_ALICE, content="q")
            self.assertEqual(non_json.status_code, 415)

            async def chunks():
                yield b'{"prompt":"' + b"x" * 40000
                yield b"x" * 30000 + b'"}'

            duplicate = list(headers.items()) + [("Content-Type", "text/plain")]
            non_json = await http.post("/chat", headers=duplicate, json={"prompt": "q"})
            self.assertEqual(non_json.status_code, 415)
            too_big = await http.post("/chat/stream", headers=headers, content=chunks())
            self.assertEqual(too_big.status_code, 413)
        self.assertFalse(self.settings.session_dir.exists())

    async def test_json_and_sse_reopen_owned_session_with_a_single_authoritative_done(self):
        async with client_for(self.settings) as http:
            first = await http.post("/chat", headers=_ALICE, json={"prompt": "hello"})
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.json()["reply"], "[echo] hello")
            sid = first.json()["session_id"]
        async with client_for(self.settings) as http:
            prompt = "你好\n\nevent: forged\r\ndata: x"
            body = {"prompt": prompt, "session_id": sid}
            response = await http.post("/chat/stream", headers=_ALICE, json=body)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            self.assertEqual(response.headers["cache-control"], "no-store")
            events = frames(response)
            kinds = [kind for kind, _ in events]
            self.assertEqual(kinds, ["started", "context", "delta", "delta", "done"])
            self.assertEqual(events[1][1]["kept_turns"], 1)
            final = events[-1][1]
            self.assertEqual(final["session_id"], sid)
            self.assertEqual(final["run_id"], events[0][1]["run_id"])
            self.assertEqual(final["request_id"], events[0][1]["request_id"])
            self.assertEqual(final["reply"], "[echo] " + prompt)
            self.assertEqual(set(final), set(first.json()))
            history = await http.get(f"/sessions/{sid}", headers=_ALICE)
            self.assertEqual([m["text"] for m in history.json()["messages"]], [
                "hello", "[echo] hello", prompt, final["reply"],
            ])
            self.assertEqual((await http.get(f"/sessions/{sid}", headers=_BOB)).status_code, 404)
            unknown = await http.get("/sessions/%20", headers=_ALICE)
            self.assertEqual(unknown.status_code, 404)
            body["metadata"] = {"user_id": "alice"}
            forbidden = await http.post("/chat/stream?user_id=alice", headers=_BOB, json=body)
            self.assertEqual(forbidden.status_code, 404)
            self.assertEqual(forbidden.json(), {"error": "session_not_found"})

    async def test_explicit_approval_is_for_one_owner_and_one_exact_pending_call(self):
        model = Script(self.first, self.second, Reply("complete"))
        async with client_for(self.settings, model=model, plugins=[self.plugin]) as http:
            response = await http.post("/chat/stream", headers=_ALICE, json={"prompt": "write"})
            events = frames(response)
            self.assertEqual([e[0] for e in events], ["started", "context", "approval", "done"])
            first = events[-1][1]
            self.assertEqual(first["status"], "waiting_approval")
            self.assertEqual(first["pending"]["arguments"], {"argument": "one"})
            sid = first["session_id"]
            selector = {"session_id": sid, "run_id": first["run_id"], "call_id": "c1"}
            self.execute.assert_not_awaited()
        async with client_for(self.settings, model=model, plugins=[self.plugin]) as http:
            for action in ("approve", "reject"):
                url = f"/approvals/{action}"
                foreign = await http.post(url, headers=_BOB, json=selector)
                self.assertEqual(foreign.status_code, 404)
                bad = {**selector, "arguments": {"argument": "forged"}}
                self.assertEqual((await http.post(url, headers=_ALICE, json=bad)).status_code, 400)
                bad = {**selector, "call_id": "stale"}
                self.assertEqual((await http.post(url, headers=_ALICE, json=bad)).status_code, 409)
            self.execute.assert_not_awaited()
            path = "/approvals/approve"
            second = await http.post(path, headers=_ALICE, json=selector)
            self.assertEqual(second.json()["pending"]["call_id"], "c2")
            self.execute.assert_awaited_once_with("one")
            stale = await http.post(path, headers=_ALICE, json=selector)
            self.assertEqual(stale.status_code, 409)
            selector["call_id"] = "c2"
            result = await http.post(path, headers=_ALICE, json=selector)
            self.assertEqual(result.json()["reply"], "complete")
            self.assertEqual(self.execute.await_count, 2)
            history = await http.get(f"/sessions/{sid}", headers=_ALICE)
            self.assertNotIn("raw secret result", history.text)
            self.assertIsNone(history.json()["pending"])

    async def test_two_concurrent_approval_requests_cannot_execute_the_same_write_twice(self):
        started, finish = asyncio.Event(), asyncio.Event()

        async def blocked_write(argument):
            started.set()
            await finish.wait()
            return "done"

        self.execute.side_effect = blocked_write
        model = Script(self.first, Reply("done"))
        async with client_for(self.settings, model=model, plugins=[self.plugin]) as http:
            body = (await http.post("/chat", headers=_ALICE, json={"prompt": "write"})).json()
            selector = {"session_id": body["session_id"], "run_id": body["run_id"], "call_id": "c1"}
            path = "/approvals/approve"
            first = asyncio.create_task(http.post(path, headers=_ALICE, json=selector))
            try:
                await asyncio.wait_for(started.wait(), 3)
                replay = await http.post(path, headers=_ALICE, json=selector)
                self.assertEqual(replay.status_code, 409)
            finally:
                finish.set()
                result = await first
            self.assertEqual(result.json()["reply"], "done")
            self.execute.assert_awaited_once_with("one")

    async def test_configured_input_limit_is_applied_before_the_model(self):
        model = Script(Reply("unexpected"))
        settings = Settings.from_env({"AGENT_MAX_INPUT_TOKENS": "5"})
        async with client_for(settings, model=model) as http:
            request = {"prompt": "more than one token"}
            plain = await http.post("/chat", headers=_ALICE, json=request)
            self.assertEqual(plain.status_code, 413)
            self.assertEqual(plain.json(), {"error": "context_overflow"})
            events = frames(await http.post("/chat/stream", headers=_ALICE, json=request))
            self.assertEqual([kind for kind, _ in events], ["started", "error"])
            self.assertEqual(events[-1][1], plain.json())
        self.assertEqual(model.calls, 0)

    async def test_rejection_never_starts_a_tool_or_model(self):
        model = Script(self.first)
        async with client_for(self.settings, model=model, plugins=[self.plugin]) as http:
            waiting = (await http.post("/chat", headers=_ALICE, json={"prompt": "write"})).json()
            selector = {"session_id": waiting["session_id"], "run_id": waiting["run_id"],
                        "call_id": waiting["pending"]["call_id"]}
            reject = await http.post("/approvals/reject", headers=_ALICE, json=selector)
            self.assertEqual(reject.json()["status"], "rejected")
            again = await http.post("/approvals/approve", headers=_ALICE, json=selector)
            self.assertEqual(again.status_code, 409)
        self.assertEqual(model.calls, 1)
        self.execute.assert_not_awaited()

    async def test_provider_exception_is_sanitized_before_and_after_stream_headers(self):
        class Broken:
            async def stream(self, messages, tools):
                yield TextChunk("preview")
                raise ConnectionAbortedError("private URL and token")

        async with client_for(Settings(), model=Broken()) as http:
            plain = await http.post("/chat", headers=_ALICE, json={"prompt": "q"})
            self.assertEqual(plain.status_code, 502)
            self.assertEqual(plain.json(), {"error": "model_unavailable"})
            partial = await http.post("/chat/stream", headers=_ALICE, json={"prompt": "q"})
            self.assertEqual(partial.status_code, 200)
            events = frames(partial)
            self.assertEqual([kind for kind, _ in events], ["started", "context", "delta", "error"])
            self.assertEqual(events[-1][1], plain.json())
            self.assertNotIn("private", partial.text)

    async def test_progress_keeps_sse_and_json_alive_beyond_the_idle_limit(self):
        class Streaming:
            async def stream(self, messages, tools):
                for chunk in ("long", " ", "report", "!"):
                    await asyncio.sleep(0.065)
                    yield TextChunk(chunk)
                yield Reply("long report!")

        async with client_for(Settings(timeout=0.2), model=Streaming()) as http:
            plain, streamed = await asyncio.gather(*(
                http.post(path, headers=_ALICE, json={"prompt": "q"})
                for path in ("/chat", "/chat/stream")
            ))
        self.assertEqual(plain.status_code, 200)
        self.assertEqual(plain.json()["reply"], "long report!")
        events = frames(streamed)
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1]["reply"], "long report!")
        self.assertEqual([k for k, _ in events].count("delta"), 4)

    async def test_stalled_sse_send_is_bounded_and_never_retries_the_stalled_socket(self):
        closed = asyncio.Event()
        attempts = []

        class Streaming:
            async def stream(self, messages, tools):
                try:
                    yield TextChunk("preview")
                    yield Reply("must not commit")
                finally:
                    closed.set()

        async def blocked(message):
            body = message.get("body", b"")
            if body.startswith(b"event: delta"):
                attempts.append("delta")
                await asyncio.Event().wait()
            elif body.startswith((b"event: error", b"event: done")):
                attempts.append("unexpected")

        app = create_app(Settings(timeout=0.1), tokens=_TOKENS, model=Streaming())
        async with app.router.lifespan_context(app):
            await self._request(app, "/chat/stream", asyncio.Event(), blocked)
        self.assertEqual(attempts, ["delta"])
        self.assertTrue(closed.is_set())

    async def test_deadline_interrupts_pending_provider_and_frees_chat(self):
        closed = asyncio.Event()

        class Waiting:
            async def complete(self, messages, tools):
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        async with client_for(Settings(timeout=0.1), model=Waiting()) as http:
            response = await http.post("/chat/stream", headers=_ALICE, json={"prompt": "q"})
            events = frames(response)
            self.assertEqual(events[-1], ("error", {"error": "timeout"}))
            self.assertTrue(closed.is_set())
            session_id = events[0][1]["session_id"]
            history = await http.get(f"/sessions/{session_id}", headers=_ALICE)
            self.assertEqual(history.json()["messages"], [])
            plain = await http.post("/chat", headers=_ALICE, json={"prompt": "q"})
            self.assertEqual(plain.status_code, 504)

    async def test_disconnect_during_generation_closes_stream_and_session(self):
        await self._disconnect(disconnect_on_send=False)

    async def test_broken_pipe_closes_stream_and_session_without_sending_error(self):
        await self._disconnect(disconnect_on_send=True)

    async def _disconnect(self, *, disconnect_on_send):
        disconnected = asyncio.Event()
        log = []
        sent = []

        class Waiting:
            async def stream(self, messages, tools):
                try:
                    yield TextChunk("preview")
                    disconnected.set()
                    await asyncio.Event().wait()
                finally:
                    log.append("provider_closed")

        def setup(ctx):
            ctx.on(RunEnded, lambda event: log.append(event.status))
            ctx.on_close(lambda: log.append("plugin_closed"))

        app = create_app(self.settings, tokens=_TOKENS, model=Waiting(),
                         plugins=[Plugin("log", setup=setup)])

        async def send(message):
            body = message.get("body", b"")
            if disconnect_on_send and body.startswith(b"event: delta"):
                raise BrokenPipeError
            sent.append(body)

        async with app.router.lifespan_context(app):
            await self._request(app, "/chat/stream", disconnected, send)
            self.assertIn("provider_closed", log)
            self.assertEqual(log.count("cancelled"), 1)
            self.assertNotIn(b"event: done", b"".join(sent))
            self.assertNotIn(b"event: error", b"".join(sent))
            sid = json.loads(sent[1].split(b"data: ")[1])["session_id"]
            async with app.state.host.chat.sessions.open("alice", sid) as session:
                self.assertEqual(session.history, ())
                self.assertEqual(next(iter(session.turns.values())).status, "cancelled")
        self.assertEqual(log[-1], "plugin_closed")

    async def test_disconnect_already_received_does_not_start_a_model(self):
        disconnected = asyncio.Event()
        disconnected.set()
        model = Script(Reply("too late"))
        app = create_app(Settings(), tokens=_TOKENS, model=model)
        send = AsyncMock()
        async with app.router.lifespan_context(app):
            await self._request(app, "/chat", disconnected, send)
        self.assertEqual(model.calls, 0)
        send.assert_not_awaited()

    async def test_broken_pipe_while_reporting_provider_failure_is_not_retried(self):
        class Broken:
            async def complete(self, messages, tools):
                raise ConnectionError

        app = create_app(Settings(), tokens=_TOKENS, model=Broken())
        attempts = []

        async def send(message):
            if b"model_unavailable" in message.get("body", b""):
                attempts.append(message)
                raise BrokenPipeError

        async with app.router.lifespan_context(app):
            for path in ("/chat", "/chat/stream"):
                await self._request(app, path, asyncio.Event(), send)
        self.assertEqual(len(attempts), 2)

    async def _request(self, app, path, disconnected, send):
        scope = {
            "type": "http", "method": "POST", "path": path, "query_string": b"",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "headers": [(b"authorization", b"Bearer token-a"),
                        (b"content-type", b"application/json")],
        }
        first = True

        async def receive():
            nonlocal first
            if first:
                first = False
                return {"type": "http.request", "body": b'{"prompt":"q"}'}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        await asyncio.wait_for(app(scope, receive, send), 3)

"""ASGI factory: application lifespan owns clients and plugins, never the request body."""
from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import asynccontextmanager
from functools import partial

from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from agent_runtime import Model, Plugin, StreamingModel
from apps.shared import Host, Settings, open_host
from apps.shared.wire import error_code, session_data

from .admission import BodyTooLarge, Credentials, parse
from .transport import deliver, failure, until_disconnect


class _Post:
    def __init__(self, auth: Credentials, action: str) -> None:
        self.auth = auth
        self.action = action

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope, receive)
        user = self.auth.authenticate(request)
        if user is None:
            await failure("unauthorized", 401)(scope, receive, send)
            return
        types = request.headers.getlist("content-type")
        if len(types) != 1 or types[0].partition(";")[0].strip().lower() != "application/json":
            await failure("expected_json", 415)(scope, receive, send)
            return
        host: Host = request.app.state.host
        try:
            async with asyncio.timeout(host.timeout):
                command = await parse(request, decision=self.action in ("approve", "reject"))
        except ClientDisconnect:
            return
        except BodyTooLarge:
            await failure("body_too_large", 413)(scope, receive, send)
        except (ValueError, TypeError, RecursionError):
            await failure("invalid_request", 400)(scope, receive, send)
        except TimeoutError:
            await failure("timeout", 408)(scope, receive, send)
        else:
            operation = partial(deliver, host, user, command, self.action, request, send)
            await until_disconnect(receive, operation)


def create_app(
    settings: Settings | None = None,
    *,
    tokens: Mapping[str, str] | None = None,
    model: Model | StreamingModel | None = None,
    plugins: Iterable[Plugin] = (),
) -> Starlette:
    """Supply an explicit token → principal map, or use one local AGENT_HTTP_TOKEN."""
    auth = Credentials(
        tokens if tokens is not None else {os.getenv("AGENT_HTTP_TOKEN", ""): "http"}
    )
    config = settings if settings is not None else Settings.load(offline=model is not None)
    shared = tuple(plugins)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with open_host(config, model=model, plugins=shared) as host:
            app.state.host = host
            try:
                yield
            finally:
                del app.state.host

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def history(request: Request) -> JSONResponse:
        user = auth.authenticate(request)
        if user is None:
            return failure("unauthorized", 401)
        session_id = request.path_params["session_id"]
        if not session_id.strip():
            return failure("session_not_found", 404)
        host: Host = request.app.state.host
        try:
            async with (
                asyncio.timeout(host.timeout),
                host.chat.sessions.open(user, session_id) as session,
            ):
                return JSONResponse(session_data(session), headers={"Cache-Control": "no-store"})
        except Exception as exc:  # noqa: BLE001 - never leak payloads or storage paths.
            status, code = error_code(exc)
            return failure(code, status)

    return Starlette(lifespan=lifespan, routes=[
        Route("/health", health),
        Route("/chat", _Post(auth, "chat"), methods=["POST"]),
        Route("/chat/stream", _Post(auth, "stream"), methods=["POST"]),
        Route("/sessions/{session_id}", history),
        Route("/approvals/approve", _Post(auth, "approve"), methods=["POST"]),
        Route("/approvals/reject", _Post(auth, "reject"), methods=["POST"]),
    ])

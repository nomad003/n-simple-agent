"""Chat-to-HTTP projection with pull-based streaming and explicit disconnect cleanup."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from contextlib import aclosing, suppress

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import Message, Receive, Send

from agent_runtime import ChatEvent, ChatRequest, ChatResponse, ChatResume
from apps.shared import Host
from apps.shared.wire import error_code, event_data, response_data


class _Disconnected(Exception):
    """The ASGI send failed, as distinct from a provider connection failure."""


def frame(event: ChatEvent) -> bytes:
    name, data = event_data(event)
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"event: {name}\ndata: {body}\n\n".encode()


def failure(code: str, status: int) -> JSONResponse:
    headers = {"Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse({"error": code}, status_code=status, headers=headers)


async def _disconnect(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


async def until_disconnect(receive: Receive, send_response: Callable[[], Awaitable[None]]) -> None:
    """After body admission the only reader watches for a client going away."""
    monitor = asyncio.create_task(_disconnect(receive))

    async def respond() -> None:
        # A queued disconnect can win before even a synchronous model or tool is started.
        if not monitor.done():
            await send_response()

    response = asyncio.create_task(respond())
    try:
        await asyncio.wait((response, monitor), return_when=asyncio.FIRST_COMPLETED)
        if response.done():
            await response
        else:
            await monitor
    finally:
        for task in (response, monitor):
            if not task.done():
                task.cancel()
        await asyncio.gather(response, monitor, return_exceptions=True)


async def deliver(
    host: Host, user: str, command: ChatRequest | ChatResume, action: str,
    request: Request, send: Send,
) -> None:
    async def transmit(message: Message) -> None:
        # Chat bounds upstream waits. Bound each downstream write separately, never
        # the whole stream. A stalled socket cannot receive a second error frame.
        try:
            async with asyncio.timeout(host.timeout):
                await send(message)
        except OSError as exc:  # Includes TimeoutError, not task cancellation.
            raise _Disconnected from exc

    started = False
    try:
        if isinstance(command, ChatResume):
            if action == "approve":
                data = response_data(await host.approve(user, command))
            elif action == "reject":
                async with asyncio.timeout(host.timeout):
                    await host.chat.reject(command, user_id=user)
                data = {"status": "rejected", "session_id": command.session_id,
                        "run_id": command.run_id}
            else:
                raise ValueError("expected an explicit approval decision")
        elif action == "stream":
            async with aclosing(host.chat.stream(command, user_id=user)) as events:
                async for event in events:
                    chunk = frame(event)
                    if not started:
                        # Admit the request before committing HTTP 200.
                        await transmit({
                            "type": "http.response.start", "status": 200,
                            "headers": [
                                (b"content-type", b"text/event-stream; charset=utf-8"),
                                (b"cache-control", b"no-store"), (b"x-accel-buffering", b"no"),
                            ],
                        })
                        started = True
                    final = isinstance(event, ChatResponse)
                    await transmit({"type": "http.response.body", "body": chunk,
                                    "more_body": not final})
                    if final:
                        return  # `done` is itself the last frame, not a preview.
            raise RuntimeError("missing terminal chat response")
        else:
            data = response_data(await host.chat.run(command, user_id=user))
        response = JSONResponse(data, headers={"Cache-Control": "no-store"})
    except _Disconnected:
        return
    except Exception as exc:  # noqa: BLE001 - only allowlisted error codes cross the wire.
        status, code = error_code(exc)
        if started:
            body = f'event: error\ndata: {{"error":"{code}"}}\n\n'.encode()
            with suppress(_Disconnected):
                await transmit({"type": "http.response.body", "body": body})
            return
        response = failure(code, status)
    with suppress(_Disconnected):
        await response(request.scope, request.receive, transmit)

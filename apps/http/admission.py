"""Strict JSON admission and owner selection for the optional HTTP host."""
from __future__ import annotations

import json
import secrets
from collections.abc import Mapping
from typing import Any

from starlette.requests import Request

from agent_runtime import ChatRequest, ChatResume

_MAX_BODY = 64 * 1024


class Credentials:
    """Host-owned bearer token → principal mapping. Never trust a body or query user ID."""

    def __init__(self, tokens: Mapping[str, str]) -> None:
        if not tokens or any(
            not token or not token.isascii() or not token.isprintable() or " " in token
            or not user.strip() for token, user in tokens.items()
        ):
            raise ValueError("configure a non-empty AGENT_HTTP_TOKEN")
        self._tokens = dict(tokens)

    def authenticate(self, request: Request) -> str | None:
        headers = request.headers.getlist("authorization")
        if len(headers) != 1:
            return None
        scheme, _, supplied = headers[0].partition(" ")
        if scheme.lower() != "bearer" or not supplied.isascii():
            return None
        for token, user in self._tokens.items():
            if secrets.compare_digest(token, supplied):
                return user
        return None


class BodyTooLarge(ValueError):
    pass


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON field")
    return data


async def parse(request: Request, *, decision: bool) -> ChatRequest | ChatResume:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_BODY:
            raise BodyTooLarge
        body.extend(chunk)
    data = json.loads(body.decode("utf-8"), object_pairs_hook=_object)
    if not isinstance(data, dict):
        raise TypeError("expected a JSON object")
    # Reject lone escaped surrogates before they reach a session or SSE encoder.
    json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if decision:
        if data.keys() != {"session_id", "run_id", "call_id"}:
            raise ValueError("expected an approval selector")
        return ChatResume(**data)
    if "prompt" not in data or data.keys() - {"prompt", "session_id", "metadata"}:
        raise ValueError("expected a chat request")
    return ChatRequest(**data)

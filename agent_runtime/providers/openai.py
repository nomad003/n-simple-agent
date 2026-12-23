"""OpenAI-compatible Chat Completions adapter, one function call per step."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

import httpx
from httpx_sse import aconnect_sse

from agent_runtime import (
    ContextNote,
    Message,
    ModelOutput,
    ModelProtocolError,
    Reply,
    SystemMessage,
    TextChunk,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)


def _message(message: Message) -> dict[str, Any]:
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.text}
    if isinstance(message, ContextNote):
        # Never promote retrieved data or summaries to the system role.
        return {"role": "user", "content": message.render()}
    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.text}
    if isinstance(message, Reply):
        return {"role": "assistant", "content": message.text}
    if isinstance(message, ToolResult):
        return {"role": "tool", "tool_call_id": message.call_id, "content": message.text}
    return {
        "role": "assistant",
        "tool_calls": [{
            "id": message.call_id,
            "type": "function",
            "function": {
                "name": message.name,
                "arguments": json.dumps(message.arguments_dict(), ensure_ascii=False),
            },
        }],
    }


def _tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.json_schema(),
        },
    }


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise ModelProtocolError("duplicate JSON field in tool arguments")
        fields[key] = value
    return fields


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ModelProtocolError("expected a JSON object in Chat Completions stream")
    return value


def _text(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ModelProtocolError("expected a string in Chat Completions delta")
    return value


@dataclass(slots=True)
class _Completion:
    """Per-request decoder. Never execute tools or convert truncated text to success."""

    text: list[str] = field(default_factory=list)
    finish: str = ""
    call_id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)

    def accept(self, chunk: dict[str, Any]) -> str:
        if chunk.get("error") is not None:
            raise ModelProtocolError("provider reported a stream error")
        choices = chunk.get("choices")
        if choices == [] and chunk.get("usage") is not None:
            return ""  # Optional accounting chunk after the final choice.
        if not isinstance(choices, list) or len(choices) != 1 or self.finish:
            raise ModelProtocolError("expected one active completion choice")
        choice = _object(choices[0])
        delta = _object(choice.get("delta"))
        if choice.get("index", 0) != 0 or delta.get("function_call") or delta.get("refusal"):
            raise ModelProtocolError("unsupported completion delta")
        content = _text(delta.get("content"))
        if content:
            self.text.append(content)
        calls = delta.get("tool_calls")
        if calls is not None and calls != []:
            if not isinstance(calls, list) or len(calls) != 1:
                raise ModelProtocolError("only one tool call per step is supported")
            self._tool_delta(_object(calls[0]))
        self.finish = _text(choice.get("finish_reason"))
        return content

    def _tool_delta(self, call: dict[str, Any]) -> None:
        if call.get("index", 0) != 0 or call.get("type") not in (None, "function"):
            raise ModelProtocolError("unexpected tool call index or type")
        function = _object(call.get("function"))
        call_id = _text(call.get("id"))
        if call_id and self.call_id:
            raise ModelProtocolError("multiple tool call ids in one step")
        self.call_id = call_id or self.call_id
        self.name += _text(function.get("name"))
        self.arguments.append(_text(function.get("arguments")))

    def result(self) -> Reply | ToolCall:
        if self.finish == "stop" and not self.arguments:
            return Reply("".join(self.text))
        if self.finish != "tool_calls" or not self.call_id or not self.name:
            raise ModelProtocolError("incomplete or unsupported completion")
        try:
            args = _object(json.loads("".join(self.arguments), object_pairs_hook=_unique_fields))
        except json.JSONDecodeError as exc:
            raise ModelProtocolError("invalid tool argument JSON") from exc
        return ToolCall(self.call_id, self.name, arguments=args)


@dataclass(frozen=True, slots=True)
class OpenAIChatModel:
    """The host owns the client's API base, credentials, timeout and lifetime."""

    client: httpx.AsyncClient
    model: str

    async def stream(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...]
    ) -> AsyncIterator[ModelOutput]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_message(message) for message in messages],
            "stream": True,
        }
        if tools:
            payload["tools"] = [_tool(spec) for spec in tools]
            payload["parallel_tool_calls"] = False

        completion = _Completion()
        async with aconnect_sse(self.client, "POST", "chat/completions", json=payload) as source:
            source.response.raise_for_status()
            async with aclosing(source.aiter_sse()) as events:
                async for event in events:
                    if event.event == "error":
                        raise ModelProtocolError("provider reported a stream error")
                    if not event.data:
                        continue
                    if event.data.strip() == "[DONE]":
                        break
                    try:
                        chunk = _object(event.json())
                    except json.JSONDecodeError as exc:
                        raise ModelProtocolError("invalid Chat Completions JSON") from exc
                    content = completion.accept(chunk)
                    if content:
                        yield TextChunk(content)
                else:
                    raise ModelProtocolError("provider stream ended before [DONE]")
        yield completion.result()

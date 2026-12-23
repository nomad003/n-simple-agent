"""Provider-neutral, additive input accounting. No tokenizer dependency."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from ..contracts import ContextNote, Message, ToolCall, ToolResult, ToolSpec


def estimate_tokens(text: str) -> int:
    """A UTF-8 heuristic, not a provider token count. Override for a known tokenizer."""
    return (len(text.encode("utf-8")) + 2) // 3


class ContextOverflow(ValueError):
    """Even the non-evictable part of a step does not fit."""

    def __init__(self, required_tokens: int, input_limit: int) -> None:
        self.required_tokens = required_tokens
        self.input_limit = input_limit
        super().__init__(
            f"required context costs {required_tokens} tokens, input limit is {input_limit}"
        )


@dataclass(frozen=True, slots=True)
class ContextBudget:
    window_tokens: int
    reserved_output_tokens: int = 0
    safety_margin_tokens: int = 0
    max_tool_result_tokens: int | None = None
    max_summary_tokens: int = 256
    count_tokens: Callable[[str], int] = estimate_tokens

    def __post_init__(self) -> None:
        for key in (
            "window_tokens", "reserved_output_tokens", "safety_margin_tokens",
            "max_summary_tokens", "max_tool_result_tokens",
        ):
            value = getattr(self, key)
            if key == "max_tool_result_tokens" and value is None:
                continue
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid {key}")
        if self.input_limit <= 0:
            raise ValueError("context window must leave a positive input limit")
        if not callable(self.count_tokens):
            raise TypeError("count_tokens must be callable")
        limit = self.max_tool_result_tokens
        if limit is not None and limit < max(1, self.cost("…")):
            raise ValueError("max_tool_result_tokens must fit a truncation marker")

    @property
    def input_limit(self) -> int:
        return self.window_tokens - self.reserved_output_tokens - self.safety_margin_tokens

    def cost(self, text: str) -> int:
        value = self.count_tokens(text)
        if type(value) is not int or value < 0:
            raise ValueError("count_tokens must return a non-negative integer")
        return value

    def measure(self, item: Message | ToolSpec) -> int:
        """Charge framing plus all model-visible fields, including tool IDs and JSON."""
        if isinstance(item, ToolSpec):
            body = {
                "name": item.name, "description": item.description,
                "parameters": item.json_schema(),
            }
        elif isinstance(item, ToolCall):
            body = {"id": item.call_id, "name": item.name, "arguments": item.arguments_dict()}
        elif isinstance(item, ToolResult):
            return 4 + self.cost(item.call_id) + self.cost(item.text)
        else:
            return 4 + self.cost(item.render() if isinstance(item, ContextNote) else item.text)
        return 4 + self.cost(json.dumps(body, ensure_ascii=False, sort_keys=True))

    def cap_results(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        """Project bulky results without touching the source messages or tool arguments."""
        limit = self.max_tool_result_tokens
        if limit is None:
            return messages
        return tuple(
            self.fit_result(item, limit) if isinstance(item, ToolResult) else item
            for item in messages
        )

    def fit_result(self, result: ToolResult, limit: int) -> ToolResult:
        text = self.shorten(result.text, max(limit, self.cost("…")))
        return result if text == result.text else ToolResult(result.call_id, text)

    def shorten(self, text: str, limit: int) -> str:
        """Fit a visibly shortened copy. Search code points, not arbitrary UTF-8 bytes."""
        if self.cost(text) <= limit:
            return text
        if self.cost("…") > limit:
            return ""
        low, high = 0, len(text)
        while high - low > 1:
            mid = (low + high) // 2
            if self.cost(text[:mid] + "…") <= limit:
                low = mid
            else:
                high = mid
        return text[:low] + "…"

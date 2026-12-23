"""One model/tool loop. No plugin discovery, session, transport or trace code."""
from __future__ import annotations

from collections.abc import Callable, Mapping

from .contracts import Message, Model, Reply, Tool, ToolCall, ToolResult, UserMessage


class StepLimitExceeded(RuntimeError):
    """A tool call would leave no model step to consume its result."""


async def run_loop(
    prompt: str,
    *,
    model: Model,
    tools: Mapping[str, Tool],
    max_steps: int,
    on_message: Callable[[Message], None],
) -> Reply:
    history: list[Message] = []
    seen_calls: set[str] = set()
    specs = tuple(tool.spec for tool in tools.values())

    def append(message: Message) -> None:
        history.append(message)
        on_message(message)

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be non-empty text")
    append(UserMessage(prompt))
    for step in range(1, max_steps + 1):
        # Reserve the last model call for an answer, not another side effect.
        action = await model.complete(tuple(history), specs if step < max_steps else ())
        if isinstance(action, Reply):
            if not isinstance(action.text, str) or not action.text.strip():
                raise ValueError("model returned an empty reply")
            append(action)
            return action
        if not isinstance(action, ToolCall):
            raise TypeError("model must return Reply or ToolCall")
        if not isinstance(action.call_id, str) or not action.call_id.strip():
            raise ValueError("tool call requires an id")
        if action.call_id in seen_calls:
            raise ValueError(f"duplicate tool call id: {action.call_id}")
        if not isinstance(action.argument, str):
            raise TypeError("tool argument must be text")
        if step == max_steps:
            break
        if not isinstance(action.name, str) or action.name not in tools:
            raise ValueError(f"unknown tool: {action.name}")

        seen_calls.add(action.call_id)
        append(action)
        output = await tools[action.name].execute(action.argument)
        if not isinstance(output, str):
            raise TypeError("tool result must be text")
        append(ToolResult(action.call_id, output))

    raise StepLimitExceeded(f"model step limit reached: {max_steps}")

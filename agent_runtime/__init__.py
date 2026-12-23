"""Public contracts for hosts, model adapters and plugins."""
from .contracts import Message, Model, Reply, Tool, ToolCall, ToolResult, ToolSpec, UserMessage
from .events import Event, MessageAdded, Observer, RunEnded, RunStarted
from .loop import StepLimitExceeded
from .plugins import Plugin
from .runtime import AgentRuntime

__all__ = [
    "AgentRuntime", "Event", "Message", "MessageAdded", "Model", "Observer", "Plugin",
    "Reply", "RunEnded", "RunStarted", "StepLimitExceeded", "Tool", "ToolCall", "ToolResult",
    "ToolSpec", "UserMessage",
]

"""Public contracts for hosts, model adapters and plugins."""
from .contracts import (
    Message,
    Model,
    ModelOutput,
    Reply,
    StreamingModel,
    TextChunk,
    Tool,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from .events import Event, MessageAdded, Observer, RunEnded, RunStarted, TextDelta
from .loop import StepLimitExceeded
from .model import ModelProtocolError
from .plugins import Plugin
from .runtime import AgentRuntime

__all__ = [
    "AgentRuntime", "Event", "Message", "MessageAdded", "Model", "ModelOutput",
    "ModelProtocolError", "Observer", "Plugin", "Reply", "RunEnded", "RunStarted",
    "StepLimitExceeded", "StreamingModel", "TextChunk", "TextDelta", "Tool", "ToolCall",
    "ToolResult", "ToolSpec", "UserMessage",
]

"""Public contracts for hosts, model adapters and plugins."""
from .contracts import (
    Message,
    Model,
    ModelOutput,
    ModelProtocolError,
    Reply,
    StreamingModel,
    TextChunk,
    ToolCall,
    ToolResult,
    UserMessage,
)
from .events import (
    Event,
    MessageAdded,
    Observer,
    RunEnded,
    RunStarted,
    TextDelta,
    ToolApprovalRequested,
)
from .loop import StepLimitExceeded
from .plugins import Plugin
from .runtime import AgentRuntime
from .tools import (
    Tool,
    ToolApprovalRequired,
    ToolApprover,
    ToolArguments,
    ToolDenied,
    ToolPermission,
    ToolPolicy,
    ToolSpec,
)

__all__ = [
    "AgentRuntime", "Event", "Message", "MessageAdded", "Model", "ModelOutput",
    "ModelProtocolError", "Observer", "Plugin", "Reply", "RunEnded", "RunStarted",
    "StepLimitExceeded", "StreamingModel", "TextChunk", "TextDelta", "Tool",
    "ToolApprovalRequested", "ToolApprovalRequired", "ToolApprover", "ToolArguments",
    "ToolCall", "ToolDenied", "ToolPermission", "ToolPolicy", "ToolResult", "ToolSpec",
    "UserMessage",
]

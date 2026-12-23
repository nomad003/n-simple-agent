"""Public contracts for hosts, model adapters and plugins."""
from .contracts import (
    BeforeModel,
    Message,
    Model,
    ModelContext,
    ModelOutput,
    ModelProtocolError,
    Reply,
    StreamingModel,
    SystemMessage,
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
from .plugins import Plugin, PluginContext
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
    "AgentRuntime", "BeforeModel", "Event", "Message", "MessageAdded", "Model", "ModelContext",
    "ModelOutput", "ModelProtocolError", "Observer", "Plugin", "PluginContext", "Reply",
    "RunEnded", "RunStarted", "StepLimitExceeded", "StreamingModel", "SystemMessage",
    "TextChunk", "TextDelta", "Tool",
    "ToolApprovalRequested", "ToolApprovalRequired", "ToolApprover", "ToolArguments",
    "ToolCall", "ToolDenied", "ToolPermission", "ToolPolicy", "ToolResult", "ToolSpec",
    "UserMessage",
]

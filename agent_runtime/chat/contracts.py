"""Transport-neutral chat input, host context and response projections."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from ..events import ContextPrepared, TextDelta, ToolApprovalRequested
from ..plugins import Plugin
from ..session import PendingApproval
from ..values import freeze_object


def _required(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """Client text and optional data. Identity and executable plugins are host inputs."""

    prompt: str
    session_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _required("prompt", self.prompt)
        if self.session_id is not None:
            _required("session_id", self.session_id)
        object.__setattr__(self, "metadata", freeze_object(self.metadata))


@dataclass(frozen=True, slots=True)
class ChatResume:
    """Select an existing proposal. This is not approval and carries no arguments."""

    session_id: str
    run_id: str
    call_id: str

    def __post_init__(self) -> None:
        _required("session_id", self.session_id)
        _required("run_id", self.run_id)
        _required("call_id", self.call_id)


@dataclass(frozen=True, slots=True)
class ChatContext:
    """A trusted host can bind plugins to the resolved request without mutating Agent."""

    request_id: str
    user_id: str
    session_id: str
    branch: str
    request: ChatRequest | ChatResume


ChatPluginFactory: TypeAlias = Callable[
    [ChatContext], Iterable[Plugin] | Awaitable[Iterable[Plugin]]
]


@dataclass(frozen=True, slots=True)
class ChatStarted:
    request_id: str
    session_id: str
    run_id: str


@dataclass(frozen=True, slots=True)
class ChatResponse:
    """The last item of a successful stream, also returned verbatim by run()."""

    request_id: str
    session_id: str
    run_id: str
    reply: str | None = None
    pending: PendingApproval | None = None

    def __post_init__(self) -> None:
        if self.reply is not None:
            _required("reply", self.reply)
        if (self.reply is None) == (self.pending is None):
            raise ValueError("expected exactly one reply or pending proposal")
        if self.pending is not None and self.pending.run_id != self.run_id:
            raise ValueError("pending proposal belongs to a different run")

    @property
    def status(self) -> Literal["completed", "waiting_approval"]:
        return "completed" if self.pending is None else "waiting_approval"

    def resume_request(self) -> ChatResume:
        if self.pending is None:
            raise ValueError("response has no pending approval")
        return ChatResume(self.session_id, self.run_id, self.pending.call.call_id)


ChatEvent: TypeAlias = (
    ChatStarted | TextDelta | ContextPrepared | ToolApprovalRequested | ChatResponse
)

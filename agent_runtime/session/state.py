"""Pure session replay. Only completed turns are nodes of a conversation branch."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

from ..contracts import Message, Reply, ToolCall, ToolResult, ToolSpec, UserMessage
from .log import SessionEntry

TurnStatus = Literal[
    "running", "waiting_approval", "executing", "completed", "failed", "cancelled",
    "interrupted", "rejected",
]


@dataclass(frozen=True, slots=True)
class PendingApproval:
    """A selector and display snapshot, never authority to execute."""

    run_id: str
    call: ToolCall
    spec: ToolSpec
    version: str


@dataclass(frozen=True, slots=True)
class SessionTurn:
    run_id: str
    parent_id: str | None
    branch: str
    max_steps: int
    messages: tuple[Message, ...]
    status: TurnStatus = "running"
    pending: PendingApproval | None = None

    @property
    def calls(self) -> tuple[ToolCall, ...]:
        return tuple(m for m in self.messages if isinstance(m, ToolCall))


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected non-empty text")
    return value


def _fields(data: Mapping[str, Any], *keys: str) -> None:
    if not isinstance(data, Mapping) or data.keys() != set(keys):
        raise ValueError("unexpected session entry fields")


def _call(data: Mapping[str, Any]) -> ToolCall:
    _fields(data, "call_id", "name", "arguments")
    return ToolCall(_text(data["call_id"]), _text(data["name"]), arguments=data["arguments"])


class SessionState:
    def __init__(self) -> None:
        self.branch = "main"
        self.heads: dict[str, str | None] = {self.branch: None}
        self.turns: dict[str, SessionTurn] = {}
        self.active: SessionTurn | None = None

    @property
    def head(self) -> str | None:
        return self.heads[self.branch]

    def ancestors(self) -> Iterator[SessionTurn]:
        cursor = self.head
        while cursor is not None:
            turn = self.turns[cursor]
            yield turn
            cursor = turn.parent_id

    def plan(self, entry: SessionEntry) -> Callable[[], None]:
        """Validate first. The returned mutation is applied only after append succeeds."""
        kind, data = entry.kind, entry.data
        if kind.startswith("branch."):
            return self._branch_change(kind, data)
        run_id = _text(data["run_id"])
        if kind == "turn.started":
            _fields(data, "run_id", "parent_id", "branch", "max_steps", "prompt")
            if self.active or run_id in self.turns:
                raise ValueError("overlapping or duplicate turn")
            if (data["branch"], data["parent_id"]) != (self.branch, self.head):
                raise ValueError("turn does not extend the selected branch")
            budget = data["max_steps"]
            if type(budget) is not int or budget < 1:
                raise ValueError("invalid step budget")
            turn = SessionTurn(
                run_id, self.head, self.branch, budget, (UserMessage(_text(data["prompt"])),),
            )
        else:
            if self.active is None or self.active.run_id != run_id:
                raise ValueError("wrong or closed turn")
            turn = self._advance(self.active, kind, data)

        def apply() -> None:
            self.turns[run_id] = turn
            open_turn = turn.status in ("running", "waiting_approval", "executing")
            self.active = turn if open_turn else None
            if turn.status == "completed":
                self.heads[self.branch] = run_id

        return apply

    def _branch_change(self, kind: str, data: Mapping[str, Any]) -> Callable[[], None]:
        if self.active:
            raise ValueError("cannot move a branch during a turn")
        name = _text(data["name"])
        if kind == "branch.selected":
            _fields(data, "name")
            if name not in self.heads:
                raise ValueError("unknown branch")
            head = self.heads[name]
        else:
            _fields(data, "name", "head")
            head = data["head"]
            if head is not None:
                target = self.turns.get(_text(head))
                if target is None or target.status != "completed":
                    raise ValueError("only a completed turn can be a branch point")
            if kind == "branch.forked":
                if name in self.heads:
                    raise ValueError("duplicate branch")
            elif kind == "branch.rewound":
                if name != self.branch or (
                    head is not None and not any(t.run_id == head for t in self.ancestors())
                ):
                    raise ValueError("rewind target must be an ancestor")
            else:
                raise ValueError("unknown branch operation")

        def apply() -> None:
            self.heads[name] = head
            self.branch = name

        return apply

    @staticmethod
    def _advance(
        turn: SessionTurn, kind: str, data: Mapping[str, Any]
    ) -> SessionTurn:
        messages = turn.messages
        if kind == "turn.aborted":
            _fields(data, "run_id", "status")
            status = data["status"]
            if status not in ("failed", "cancelled", "interrupted", "rejected"):
                raise ValueError("invalid abort status")
            if status == "rejected" and turn.pending is None:
                raise ValueError("rejection requires a pending approval")
            return replace(turn, status=cast(TurnStatus, status), pending=None)
        if kind == "turn.completed" and turn.status == "running":
            _fields(data, "run_id", "reply")
            reply = Reply(_text(data["reply"]))
            return replace(turn, status="completed", messages=(*messages, reply))
        if kind == "tool.result" and turn.status == "executing":
            _fields(data, "run_id", "call_id", "text")
            if data["call_id"] != turn.calls[-1].call_id or not isinstance(data["text"], str):
                raise ValueError("invalid tool result")
            result = ToolResult(data["call_id"], data["text"])
            return replace(turn, status="running", messages=(*messages, result))
        if kind == "approval.claimed" and turn.status == "waiting_approval":
            _fields(data, "run_id", "call_id")
            if data["call_id"] != turn.calls[-1].call_id:
                raise ValueError("wrong approval")
            return replace(turn, status="executing", pending=None)
        if kind in ("tool.started", "approval.requested") and turn.status == "running":
            call = _call(data["call"])
            if len(turn.calls) + 1 >= turn.max_steps or any(
                c.call_id == call.call_id for c in turn.calls
            ):
                raise ValueError("tool budget exhausted or duplicate call")
            if kind == "tool.started":
                _fields(data, "run_id", "call")
                return replace(turn, status="executing", messages=(*messages, call))
            _fields(data, "run_id", "call", "spec", "version")
            _fields(data["spec"], "name", "description", "parameters")
            spec = ToolSpec(**data["spec"])
            if call.name != spec.name:
                raise ValueError("approval does not match tool")
            spec.validate(call.arguments)
            pending = PendingApproval(turn.run_id, call, spec, _text(data["version"]))
            return replace(
                turn, status="waiting_approval", messages=(*messages, call), pending=pending,
            )
        raise ValueError(f"illegal {kind} while {turn.status}")

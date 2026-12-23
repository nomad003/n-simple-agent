"""Bind one invocation to the selected branch without subscribing to telemetry."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from uuid import uuid4

from ..contracts import Message, Reply, ToolCall, ToolResult, ToolSpec, UserMessage
from .log import SessionConflict
from .session import Session
from .state import PendingApproval


@dataclass(frozen=True, slots=True)
class Turn:
    run_id: str
    messages: tuple[Message, ...]
    max_steps: int
    prior_calls: tuple[str, ...]
    session: Session | None

    @classmethod
    @contextmanager
    def bind(
        cls, prompt: str | PendingApproval, session: Session | None, max_steps: int
    ) -> Iterator[Turn]:
        pending = prompt if isinstance(prompt, PendingApproval) else None
        if pending is not None and session is None:
            raise SessionConflict("resuming an approval requires its session")
        lease = session._exclusive(pending) if session is not None else nullcontext(None)
        with lease as active:
            history = session.context if session is not None else ()
            if active is None:
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("prompt must be non-empty text")
                yield cls(uuid4().hex, (*history, UserMessage(prompt)), max_steps, (), session)
            else:
                # Never run arguments supplied by the caller. Restore the logged proposal.
                budget = min(max_steps, active.max_steps)
                if len(active.calls) >= budget:
                    raise SessionConflict("no model step left to consume the approved result")
                yield cls(
                    active.run_id, (*history, *active.messages), budget,
                    tuple(c.call_id for c in active.calls[:-1]), session,
                )

    @property
    def waiting(self) -> bool:
        return self.session is not None and self.session.pending is not None

    async def start(self) -> None:
        last = self.messages[-1]
        if self.session is not None and isinstance(last, UserMessage):
            await self.session._append(
                "turn.started", run_id=self.run_id, parent_id=self.session.head,
                branch=self.session.branch, max_steps=self.max_steps, prompt=last.text,
            )

    async def request(self, call: ToolCall, spec: ToolSpec, version: str) -> None:
        """Write before prompting, or re-check the registered binding on resume."""
        if self.session is None:
            return
        pending = self.session.pending
        if pending is not None:
            if pending != PendingApproval(self.run_id, call, spec, version):
                raise SessionConflict("pending tool definition or version changed")
            return
        await self.session._append(
            "approval.requested", run_id=self.run_id, call=_call_data(call), version=version,
            spec={
                "name": spec.name, "description": spec.description, "parameters": spec.parameters,
            },
        )

    async def claim(self, call: ToolCall) -> None:
        """Consume an approval before invoking external code, not after its result."""
        if self.session is not None:
            if self.waiting:
                await self.session._append(
                    "approval.claimed", run_id=self.run_id, call_id=call.call_id,
                )
            else:
                await self.session._append(
                    "tool.started", run_id=self.run_id, call=_call_data(call),
                )

    async def record(self, message: Message) -> None:
        if self.session is None:
            return
        if isinstance(message, Reply):
            await self.session._append("turn.completed", run_id=self.run_id, reply=message.text)
        elif isinstance(message, ToolResult):
            await self.session._append(
                "tool.result", run_id=self.run_id, call_id=message.call_id, text=message.text,
            )

    async def abort(self, status: str, error: BaseException) -> None:
        if self.session is None or self.session._broken or self.session._closed:
            return
        if self.waiting and status != "rejected":
            return  # No effect was claimed. The host may still confirm or reject it.
        try:
            await self.session._append("turn.aborted", run_id=self.run_id, status=status)
        except Exception as exc:  # noqa: BLE001 - preserve the original error or cancellation.
            error.add_note(f"session abort also failed: {type(exc).__name__}")


def _call_data(call: ToolCall) -> dict[str, object]:
    return {"name": call.name, "call_id": call.call_id, "arguments": call.arguments}

"""One conversation tree. Neither replay nor branch operations run application code."""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from itertools import islice
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

from ..contracts import Message
from .log import JsonlLog, MemoryLog, SessionConflict, SessionCorrupt, SessionEntry
from .state import PendingApproval, SessionState, SessionTurn


class Session:
    """In-memory by default; use `async with Session.open(path)` for durable history."""

    def __init__(self, *, context_turns: int | None = None) -> None:
        if context_turns is not None and (type(context_turns) is not int or context_turns < 0):
            raise ValueError("context_turns must be a non-negative integer")
        self._context_turns = context_turns
        self._log = MemoryLog()
        self._log.entries.append(SessionEntry(1, "session.created", {"session_id": uuid4().hex}))
        self._state = SessionState()
        self._busy = False
        self._closed = False
        self._broken = False

    @classmethod
    @asynccontextmanager
    async def open(
        cls, path: str | Path, *, context_turns: int | None = None
    ) -> AsyncIterator[Session]:
        """Own a single JSONL file until the scope exits. Never retry interrupted tools."""
        session = cls(context_turns=context_turns)
        async with JsonlLog.locked(Path(path)) as log:
            await log.load(session._replay)
            if not log.entries:
                await log.append(session._log.entries[0])
            session._log = log
            active = session._state.active
            if active is not None and active.pending is None:
                await session._append("turn.aborted", run_id=active.run_id, status="interrupted")
            try:
                yield session
            finally:
                session._closed = True

    def _replay(self, entry: SessionEntry) -> None:
        if entry.sequence == 1:
            session_id = entry.data.get("session_id")
            if (
                entry.kind != "session.created" or len(entry.data) != 1
                or not isinstance(session_id, str) or not session_id.strip()
            ):
                raise SessionCorrupt("invalid session header")
            return
        try:
            self._state.plan(entry)()
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            raise SessionCorrupt(f"invalid session transition {entry.sequence}") from exc

    @property
    def session_id(self) -> str:
        return str(self._log.entries[0].data["session_id"])

    @property
    def entries(self) -> tuple[SessionEntry, ...]:
        """All facts in log order, including every branch and incomplete attempt."""
        return tuple(self._log.entries)

    @property
    def turns(self) -> Mapping[str, SessionTurn]:
        return MappingProxyType(self._state.turns.copy())

    @property
    def branch(self) -> str:
        return self._state.branch

    @property
    def head(self) -> str | None:
        return self._state.head

    @property
    def branches(self) -> Mapping[str, str | None]:
        return MappingProxyType(self._state.heads.copy())

    @property
    def pending(self) -> PendingApproval | None:
        active = self._state.active
        return active.pending if active is not None else None

    @property
    def history(self) -> tuple[Message, ...]:
        """Committed messages on the selected path, never partial turns or transient deltas."""
        return self._messages(None)

    @property
    def context(self) -> tuple[Message, ...]:
        """Bound model input by whole turns, keeping calls paired with their results."""
        return self._messages(self._context_turns)

    def _messages(self, last_turns: int | None) -> tuple[Message, ...]:
        turns = tuple(islice(self._state.ancestors(), last_turns))
        return tuple(message for turn in reversed(turns) for message in turn.messages)

    async def fork(self, name: str, *, from_turn: str | None = None) -> None:
        """Select a new branch rooted at the current head or any completed turn."""
        with self._exclusive():
            target = self.head if from_turn is None else from_turn
            await self._append("branch.forked", name=name, head=target)

    async def checkout(self, name: str) -> None:
        with self._exclusive():
            await self._append("branch.selected", name=name)

    async def rewind(self, run_id: str | None) -> None:
        """Move back to an ancestor, or to the empty root. No entries are deleted."""
        with self._exclusive():
            await self._append("branch.rewound", name=self.branch, head=run_id)

    async def reject(self, pending: PendingApproval) -> None:
        """Abandon an outstanding proposal without calling the model or any tool."""
        if not isinstance(pending, PendingApproval):
            raise TypeError("reject requires a pending approval")
        with self._exclusive(pending):
            await self._append("turn.aborted", run_id=pending.run_id, status="rejected")

    @contextmanager
    def _exclusive(self, pending: PendingApproval | None = None) -> Iterator[SessionTurn | None]:
        self._ensure_writable()
        if self._busy:
            raise SessionConflict("session already in use")
        turn = self._state.active
        if pending is not None:
            if turn is None or turn.pending is None or turn.pending != pending:
                raise SessionConflict("stale or mismatched approval")
        elif turn is not None:
            raise SessionConflict("resolve the pending approval before starting another turn")
        self._busy = True
        try:
            yield turn
        finally:
            self._busy = False

    def _ensure_writable(self) -> None:
        if self._closed or self._broken:
            raise SessionConflict("session is closed or requires reopening after a write failure")

    async def _append(self, kind: str, **data: object) -> None:
        self._ensure_writable()
        entry = SessionEntry(len(self._log.entries) + 1, kind, data)
        apply = self._state.plan(entry)
        try:
            await self._log.append(entry)
        except BaseException:
            # After an uncertain append do not retry, abort or reuse the sequence.
            self._broken = True
            raise
        apply()
        # The enclosing file scope may have closed while fsync was in flight.
        self._ensure_writable()

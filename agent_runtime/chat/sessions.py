"""Resolve an opaque conversation ID only inside its authenticated owner's namespace."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from hashlib import sha256
from pathlib import Path

from ..session import Session, SessionConflict
from .contracts import _required


class ChatSessionNotFound(LookupError):
    """Unknown IDs and another user's IDs are deliberately indistinguishable."""


class ChatSessions:
    """Local, single-event-loop directory. No file handles are cached between requests."""

    def __init__(
        self, directory: str | Path | None = None, *, context_turns: int | None = None,
    ) -> None:
        self._directory = Path(directory).resolve() if directory is not None else None
        self._context_turns = context_turns
        self._memory: dict[tuple[str, str], Session] = {}
        self._busy: set[tuple[str, str]] = set()

    @asynccontextmanager
    async def open(self, user_id: str, session_id: str | None = None) -> AsyncIterator[Session]:
        """None creates a session. A supplied ID must already exist for this owner."""
        _required("user_id", user_id)
        if session_id is not None:
            _required("session_id", session_id)
        if self._directory is not None:
            # Never interpolate a principal or a client-supplied path into the filesystem.
            owner = self._directory / sha256(user_id.encode()).hexdigest()
            async with AsyncExitStack() as stack:
                try:
                    session = await stack.enter_async_context(Session.open_named(
                        owner, session_id, context_turns=self._context_turns,
                    ))
                except FileNotFoundError:
                    if session_id is None:
                        raise  # Creation failed, not an unknown selector.
                    raise ChatSessionNotFound("unknown chat session") from None
                yield session
            return

        if session_id is None:
            session = Session(context_turns=self._context_turns)
            session_id = session.session_id
            self._memory[user_id, session_id] = session
        key = (user_id, session_id)
        if key not in self._memory:
            raise ChatSessionNotFound("unknown chat session")
        if key in self._busy:
            raise SessionConflict("chat session already in use")
        self._busy.add(key)
        try:
            yield self._memory[key]
        finally:
            self._busy.remove(key)

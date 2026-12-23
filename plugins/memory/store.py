"""Explicit, user-scoped facts in a host-selected SQLite file, separate from sessions."""
from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import TypeVar

from .retrieval import Memory, retrieve

_T = TypeVar("_T")
MAX_KEY = 128
MAX_VALUE = 1024


def _text(name: str, value: str, maximum: int | None = None) -> None:
    if not isinstance(value, str) or not value.strip() or (
        maximum is not None and len(value) > maximum
    ):
        raise ValueError(f"invalid memory {name}")


def check_scope(user_id: str, limit: int) -> None:
    _text("user_id", user_id)
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("memory limit must be between 1 and 20")


class MemoryStore:
    """Initialize once at host startup. Each operation owns a short-lived connection."""

    def __init__(self, path: str | Path) -> None:
        if str(path) == ":memory:":
            raise ValueError("long-term memory requires a file path")
        self._path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS memories ("
                " owner TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,"
                " PRIMARY KEY(owner, key)) WITHOUT ROWID"
            )

    @property
    def path(self) -> Path:
        return self._path

    async def _run(self, operation: Callable[[sqlite3.Connection], _T]) -> _T:
        def transaction() -> _T:
            with closing(sqlite3.connect(self.path)) as db, db:
                return operation(db)

        # A cancelled waiter cannot stop SQLite in a worker thread. Finish closing
        # the connection before handing the store back to the next request.
        worker = asyncio.get_running_loop().run_in_executor(None, transaction)
        cancelled = None
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError as exc:
                cancelled = exc
        result = worker.result()
        if cancelled is not None:
            raise cancelled
        return result

    async def remember(self, user_id: str, key: str, value: str) -> None:
        """Explicitly insert or replace one fact. Never ingest chat transcripts."""
        _text("user_id", user_id)
        _text("key", key, MAX_KEY)
        _text("value", value, MAX_VALUE)

        def save(db: sqlite3.Connection) -> None:
            db.execute(
                "INSERT INTO memories(owner, key, value) VALUES (?, ?, ?) "
                "ON CONFLICT(owner, key) DO UPDATE SET value = excluded.value",
                (user_id, key, value),
            )

        await self._run(save)

    async def forget(self, user_id: str, key: str) -> bool:
        _text("user_id", user_id)
        _text("key", key, MAX_KEY)

        def delete(db: sqlite3.Connection) -> bool:
            statement = "DELETE FROM memories WHERE owner = ? AND key = ?"
            return db.execute(statement, (user_id, key)).rowcount > 0

        return await self._run(delete)

    async def search(self, user_id: str, query: str, *, limit: int = 3) -> tuple[Memory, ...]:
        check_scope(user_id, limit)
        if not isinstance(query, str):
            raise TypeError("memory query must be text")

        def read(db: sqlite3.Connection) -> tuple[Memory, ...]:
            rows = db.execute("SELECT key, value FROM memories WHERE owner = ?", (user_id,))
            return retrieve((Memory(key, value) for key, value in rows), query, limit)

        return await self._run(read)

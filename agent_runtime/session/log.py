"""One append-only, versioned log per session. No model or tool dependencies."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

from ..values import freeze_object, json_object


class SessionConflict(RuntimeError):
    """Another operation owns the session, or the requested state is stale."""


class SessionCorrupt(ValueError):
    """A complete record is malformed or violates the session history."""


@dataclass(frozen=True, slots=True)
class SessionEntry:
    sequence: int
    kind: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if type(self.sequence) is not int or self.sequence < 1 or not isinstance(self.kind, str):
            raise ValueError("invalid session entry")
        object.__setattr__(self, "data", freeze_object(self.data))

    def encode(self) -> bytes:
        row = {"v": 1, "sequence": self.sequence, "kind": self.kind, "data": json_object(self.data)}
        return (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


async def _drain(worker: asyncio.Future[None]) -> None:
    # A thread keeps using the file even when its waiter is cancelled.
    cancelled = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as exc:
            cancelled = exc
    worker.result()
    if cancelled is not None:
        raise cancelled


class MemoryLog:
    """Memory is the default. Only acknowledged entries become visible."""

    def __init__(self) -> None:
        self.entries: list[SessionEntry] = []

    async def append(self, entry: SessionEntry) -> None:
        self.entries.append(entry)


class JsonlLog(MemoryLog):
    def __init__(self, file: BinaryIO) -> None:
        super().__init__()
        self._file = file
        self._writer: asyncio.Future[None] | None = None

    @classmethod
    @asynccontextmanager
    async def locked(
        cls, path: Path, *, mode: Literal["a+b", "x+b", "r+b"] = "a+b",
    ) -> AsyncIterator[JsonlLog]:
        if mode != "r+b":
            path.parent.mkdir(parents=True, exist_ok=True)
        with path.open(mode) as file:
            file.seek(0)
            try:
                if sys.platform == "win32":
                    import msvcrt

                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise SessionConflict(f"cannot lock session file: {path}") from exc
            log = cls(file)
            try:
                yield log
            finally:
                # Another task may have left its stream open when the host exited.
                if log._writer is not None:
                    await _drain(log._writer)
                # Closing the file releases the OS lock.

    async def load(self, replay: Callable[[SessionEntry], None]) -> None:
        def read() -> None:
            self._file.seek(0)
            offset = 0
            for index, line in enumerate(self._file, 1):
                terminated = line.endswith(b"\n")
                try:
                    row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if terminated or not self.entries:
                        raise SessionCorrupt(f"invalid session record {index}") from exc
                    # Only an incomplete last line following a valid session can be torn.
                    self._file.seek(offset)
                    self._file.truncate()
                    os.fsync(self._file.fileno())
                    break
                except (ValueError, RecursionError) as exc:
                    raise SessionCorrupt(f"invalid session record {index}") from exc
                try:
                    version = row.pop("v", None) if isinstance(row, dict) else None
                    if type(version) is not int or version != 1:
                        raise ValueError("unsupported session entry version")
                    entry = SessionEntry(**row)
                    if entry.sequence != index:
                        raise ValueError("non-contiguous sequence")
                except (TypeError, ValueError, RecursionError) as exc:
                    raise SessionCorrupt(f"invalid session record {index}") from exc
                replay(entry)
                if not terminated:
                    # A complete claim must never be discarded just because the LF was lost.
                    self._file.write(b"\n")
                    self._file.flush()
                    os.fsync(self._file.fileno())
                self.entries.append(entry)
                offset += len(line)

        await _drain(asyncio.get_running_loop().run_in_executor(None, read))

    async def append(self, entry: SessionEntry) -> None:
        line = entry.encode()

        def write() -> None:
            self._file.seek(0, os.SEEK_END)
            if self._file.write(line) != len(line):
                raise OSError("short session log write")
            self._file.flush()
            os.fsync(self._file.fileno())

        self._writer = asyncio.get_running_loop().run_in_executor(None, write)
        try:
            await _drain(self._writer)
            self.entries.append(entry)
        finally:
            self._writer = None

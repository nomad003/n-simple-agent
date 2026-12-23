"""Bounded, non-blocking observation. No prompts, replies, tool payloads or user IDs."""
from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Self

from agent_runtime import (
    ChatContext,
    ContextPrepared,
    Event,
    MessageAdded,
    Plugin,
    Reply,
    RunEnded,
    RunStarted,
    TextDelta,
    ToolApprovalRequested,
    ToolCall,
    ToolResult,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Trace:
    started_at: str
    started: float
    delta_chars: int = 0
    reply_chars: int = 0
    tool_calls: int = 0
    tool_results: int = 0
    approvals: int = 0
    estimated_input_tokens: int = 0
    first_delta_ms: int | None = None

    def observe(self, event: Event) -> None:
        if isinstance(event, TextDelta):
            if self.first_delta_ms is None:
                self.first_delta_ms = int((monotonic() - self.started) * 1000)
            self.delta_chars += len(event.text)
        elif isinstance(event, ContextPrepared):
            self.estimated_input_tokens += event.input_tokens
        elif isinstance(event, ToolApprovalRequested):
            self.approvals += 1
        elif isinstance(event, MessageAdded):
            if isinstance(event.message, ToolCall):
                self.tool_calls += 1
            elif isinstance(event.message, ToolResult):
                self.tool_results += 1
            elif isinstance(event.message, Reply):
                self.reply_chars = len(event.message.text)


class JsonlTelemetry:
    """One writer per host. Each completed, paused, failed or cancelled invocation is one row."""

    def __init__(self, path: str | Path, *, capacity: int = 256) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.path = Path(path)
        self._queue: asyncio.Queue[str | None] = asyncio.Queue(capacity)
        self._worker: asyncio.Task[None] | None = None
        self._counts: Counter[str] = Counter()

    @property
    def metrics(self) -> dict[str, int]:
        return dict(self._counts)

    async def __aenter__(self) -> Self:
        if self._worker is not None:
            raise RuntimeError("telemetry already active")
        self._worker = asyncio.create_task(self._write(), name="agent-telemetry")
        return self

    async def __aexit__(self, *_exc: object) -> None:
        worker, self._worker = self._worker, None
        if worker is not None:
            if not worker.done():
                await self._queue.put(None)
            await worker

    def plugin(self, context: ChatContext | None = None) -> Plugin:
        """Attach at request scope for request/session correlation, or to a standalone Agent."""
        request_id = context.request_id if context is not None else None
        session_id = context.session_id if context is not None else None
        active: dict[str, _Trace] = {}

        def observe(event: Event) -> None:
            if isinstance(event, RunStarted):
                active[event.run_id] = _Trace(datetime.now(UTC).isoformat(), monotonic())
                return
            trace = active.get(event.run_id)
            if trace is None:
                return
            if not isinstance(event, RunEnded):
                trace.observe(event)
                return
            del active[event.run_id]
            row = asdict(trace)
            row["duration_ms"] = int((monotonic() - row.pop("started")) * 1000)
            row.update(v=1, request_id=request_id, session_id=session_id,
                       run_id=event.run_id, status=event.status)
            self._counts[event.status] += 1
            self._counts["tool_results"] += trace.tool_results
            if self._worker is None or self._worker.done() or self._queue.full():
                self._counts["dropped"] += 1
                return
            self._queue.put_nowait(json.dumps(row, separators=(",", ":")) + "\n")

        return Plugin("telemetry", on_event=observe)

    def _append(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(line)

    async def _write(self) -> None:
        while (line := await self._queue.get()) is not None:
            try:
                await asyncio.to_thread(self._append, line)
            except Exception as exc:  # noqa: BLE001 - telemetry cannot stop the host.
                self._counts["write_errors"] += 1
                if self._counts["write_errors"] == 1:
                    logger.warning("trace unavailable: %s", type(exc).__name__)
            else:
                self._counts["written"] += 1

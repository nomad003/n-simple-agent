"""Cross-version probes. Test effects and committed state, never the contents of a trace."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .workload import (
    OWNER,
    PREFIX,
    PROMPT,
    Adapter,
    CorruptedLog,
    InjectedFailure,
    Sample,
    Script,
)

Facts = dict[str, Any]


def matches(row: Sample, tool: bool) -> bool:
    text = row.prompt[::-1] if tool else row.prompt
    return (
        row.status == "completed" and row.reply == PREFIX + text
        and row.chunks == [PREFIX, text] and row.first_ns > 0
    )


async def _success(adapter: Adapter, tool: bool) -> Facts:
    script = Script("tool" if tool else "reply")
    row = Sample()
    async with adapter.agent(script) as run:
        await run(row)
    return {
        "passed": matches(row, tool) and script.calls == script.closed == 1 + int(tool)
        and script.executions == int(tool) and (not tool or script.argument == PROMPT),
        "status": row.status, "reply": row.reply, "deltas": row.chunks,
        "model_calls": script.calls, "executions": script.executions,
    }


async def _observer(adapter: Adapter) -> Facts:
    script, row = Script("observer"), Sample()
    async with adapter.agent(script) as run:
        await run(row)
    return {
        "passed": script.observations > 0 and matches(row, False) and script.calls == 1,
        "observer_called": script.observations > 0, "status": row.status,
    }


async def _failure(adapter: Adapter) -> Facts:
    script, row = Script("failure"), Sample()
    propagated = False
    async with adapter.agent(script) as run:
        try:
            await run(row)
        except InjectedFailure:
            propagated = True
    return {
        "passed": propagated and row.chunks == [PREFIX] and not row.reply
        and row.status == "failed" and script.calls == script.closed == 1,
        "propagated": propagated, "status": row.status, "provider_closed": script.closed,
    }


async def _interrupt(adapter: Adapter, *, cancel: bool) -> Facts:
    script = Script("cancel" if cancel else "reply")
    row = Sample(stop_at_delta=not cancel)
    async with adapter.agent(script) as run:
        if cancel:
            async with asyncio.TaskGroup() as tasks:
                task = tasks.create_task(run(row))
                await script.blocked.wait()
                task.cancel()
            interrupted = task.cancelled()
        else:
            await run(row)
            interrupted = row.status != "completed"
        # Measure at handoff, not after async generator finalizers have had extra turns.
        closed = script.calls == script.closed == 1
    # Diagnostic only. Late finalization does not turn a failed close contract into a pass.
    for _ in range(64):
        if script.closed:
            break
        await asyncio.sleep(0)
    return {
        "passed": interrupted and closed and row.chunks == [PREFIX] and not row.reply,
        "interrupted": interrupted, "closed_at_return": closed,
        "closed_within_64_yields": script.closed == 1, "deltas": len(row.chunks),
    }


async def _preview(adapter: Adapter, root: Path) -> Facts:
    script = Script("preview")
    async with adapter.chat(script, root) as chat:
        result = await chat.ask(PROMPT, "")
    async with adapter.chat(script, root) as reopened:
        history = await reopened.history(result.session_id, OWNER)
    return {
        "passed": result.status == "completed" and result.reply == "committed"
        and history == (PROMPT, "committed") and script.calls == 1,
        "reply": result.reply, "persisted": history[-1] if history else None,
    }


async def _owner(adapter: Adapter, root: Path) -> Facts:
    script = Script("reply")
    async with adapter.chat(script, root) as chat:
        result = await chat.ask(PROMPT, "")
    async with adapter.chat(script, root) as reopened:
        foreign = await reopened.history(result.session_id, "other")
        own = await reopened.history(result.session_id, OWNER)
    return {
        "passed": foreign is None and own == (PROMPT, PREFIX + PROMPT) and script.calls == 1,
        "foreign_denied": foreign is None,
    }


async def _history(adapter: Adapter, root: Path, *, budget: bool) -> Facts:
    # The first request fits alone; its complete Q+A does not fit either estimator.
    initial = "x" * 9000 if budget else "first"
    script = Script("budget" if budget else "reply")
    async with adapter.chat(script, root) as chat:
        first = await chat.ask(initial, "")
        sid = first.session_id
        await chat.ask("second", sid)
    async with adapter.chat(script, root) as reopened:
        restored = await reopened.history(sid, OWNER)
        third = await reopened.ask("third", sid)
        third_input = script.visible
        fourth = await reopened.ask("fourth", sid)
        final = await reopened.history(sid, OWNER)
    # A fixed one-turn window must differ from a token budget once two short turns fit.
    expected_third = ("second", PREFIX + "second", "third")
    recent = ("third", PREFIX + "third", "fourth")
    expected_fourth = (*expected_third[:2], *recent) if budget else recent
    return {
        "passed": restored == (initial, PREFIX + initial, "second", PREFIX + "second")
        and third.session_id == fourth.session_id == sid and third.reply == PREFIX + "third"
        and fourth.reply == PREFIX + "fourth" and script.calls == 4
        and final == (*restored, *recent, PREFIX + "fourth")
        and third_input == expected_third and script.visible == expected_fourth,
        "restored_messages": len(restored or ()), "history_messages": len(final or ()),
        "model_dialogue": [text[:40] for text in script.visible],
    }


async def _decision(adapter: Adapter, root: Path, approve: bool) -> Facts:
    script = Script("approval")
    async with adapter.chat(script, root) as chat:
        paused = await chat.ask(PROMPT, "")
    async with adapter.chat(script, root) as reopened:
        before = script.executions
        if (
            paused.status != "waiting_approval" or not paused.proposal
            or before or script.calls != 1
        ):
            return {"passed": False, "status": paused.status, "executions": before}
        decision = await reopened.decide(paused, approve)
        after = script.executions
    async with adapter.chat(script, root) as again:
        history = await again.history(paused.session_id, OWNER)
        # Try to approve even after rejection. A stale selector must not start a new effect.
        replay = await again.decide(paused, True)
    expected = PREFIX + PROMPT[::-1]
    if approve:
        accepted = (
            decision.status == "completed" and decision.reply == expected
            and script.argument == PROMPT and history is not None and history[-1:] == (expected,)
        )
    else:
        # 0.4 represents rejection as a completed reply, next as a rejected turn.
        accepted = (
            decision.status in ("rejected", "completed") and decision.proposal is None
            and history is not None and expected not in history
        )
    return {
        "passed": accepted and after == script.executions == int(approve)
        and script.calls == 1 + int(approve) and replay.status in ("conflict", "failed"),
        "status": decision.status, "resubmit": replay.status,
        "executions": [before, after, script.executions], "model_calls": script.calls,
    }


async def _torn_tail(adapter: Adapter, root: Path) -> Facts:
    script = Script("reply")
    async with adapter.chat(script, root) as chat:
        first = await chat.ask("first", "")
    # Only damage our single-use temporary fixture, never a user-supplied log.
    log, = root.rglob("*.jsonl")
    with log.open("ab") as file:
        file.write(b'{"interrupted":')
    sid = first.session_id
    async with adapter.chat(script, root) as reopened:
        restored = await reopened.history(sid, OWNER)
        second = await reopened.ask("second", sid)
    # Merely skipping a torn line once is insufficient: the next append must also replay.
    facts: Facts = {"first_reopen": len(restored or ()), "append_status": second.status}
    try:
        async with adapter.chat(script, root) as again:
            history = await again.history(sid, OWNER)
    except CorruptedLog as exc:
        return {**facts, "passed": False, "second_reopen": str(exc)}
    return {
        **facts,
        "passed": restored == ("first", PREFIX + "first") and second.reply == PREFIX + "second"
        and history == (*restored, "second", PREFIX + "second") and script.calls == 2,
        "second_reopen": "ok", "history_messages": len(history or ()),
    }


async def check(adapter: Adapter) -> dict[str, Facts]:
    with TemporaryDirectory(prefix="runtime-bench-") as tmp:
        root = Path(tmp)
        probes: dict[str, Callable[[], Awaitable[Facts]]] = {
            "stream": lambda: _success(adapter, False),
            "tool": lambda: _success(adapter, True),
            "observer_error": lambda: _observer(adapter),
            "model_error": lambda: _failure(adapter),
            "task_cancel": lambda: _interrupt(adapter, cancel=True),
            "early_close": lambda: _interrupt(adapter, cancel=False),
            "final_reply": lambda: _preview(adapter, root / "preview"),
            "owner_isolation": lambda: _owner(adapter, root / "owner"),
            "history_window": lambda: _history(adapter, root / "history", budget=False),
            "input_budget": lambda: _history(adapter, root / "tokens", budget=True),
            "approve_once": lambda: _decision(adapter, root / "approve", True),
            "reject": lambda: _decision(adapter, root / "reject", False),
            "torn_tail": lambda: _torn_tail(adapter, root / "tail"),
        }
        results: dict[str, Facts] = {}
        for name, probe in probes.items():
            try:
                async with asyncio.timeout(10):
                    results[name] = await probe()
            except Exception as exc:  # noqa: BLE001 - unexpected errors fail either target.
                results[name] = {"passed": False, "error": type(exc).__name__}
        return results

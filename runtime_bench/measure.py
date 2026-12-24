"""Measure one warmed public Agent workload. Never time under a profiler or tracemalloc."""
from __future__ import annotations

import asyncio
import gc
import sys
import tracemalloc
from math import ceil
from statistics import median
from time import perf_counter_ns
from types import FrameType
from typing import Any

from .checks import Facts, matches
from .workload import Adapter, Run, Sample, Script


async def _batch(run: Run, script: Script, count: int, width: int) -> Facts:
    """Fixed workers, no unbounded task/queue creation. Latency starts on admission."""
    rows = [Sample(f"runtime-{i:06d}") for i in range(count)]
    first, total = [0] * count, [0] * count
    calls, tools, closed = script.calls, script.executions, script.closed
    script.peak_active = 0

    async def lane(index: int) -> None:
        for i in range(index, count, width):
            row = rows[i]
            start = perf_counter_ns()
            await run(row)
            total[i] = perf_counter_ns() - start
            first[i] = row.first_ns - start

    start = perf_counter_ns()
    async with asyncio.TaskGroup() as group:
        for index in range(min(count, width)):
            group.create_task(lane(index))
    elapsed = perf_counter_ns() - start

    # Validate outside the timed region. Never report a faster result for skipped work.
    expected_calls = count * (2 if script.use_tool else 1)
    if (
        script.calls - calls != expected_calls or script.closed - closed != expected_calls
        or script.executions - tools != (count if script.use_tool else 0)
        or script.active or script.peak_active != min(count, width)
        or not all(matches(row, script.use_tool) for row in rows)
        or not all(0 <= a <= b for a, b in zip(first, total, strict=True))
    ):
        raise RuntimeError("invalid replies, effects, model overlap or resource cleanup")
    return {
        "first_ns": first, "total_ns": total, "elapsed_ns": elapsed,
        "model_calls": script.calls - calls, "executions": script.executions - tools,
        "peak_active": script.peak_active,
    }


async def _path(run: Run, package: str) -> Facts:
    """Count unique runtime modules actually entered, excluding the driver and libraries."""
    modules: set[str] = set()

    def observe(frame: FrameType, event: str, arg: Any) -> None:
        if event == "call":
            name = frame.f_globals.get("__name__", "")
            if name == package or name.startswith(package + "."):
                modules.add(name)

    row = Sample(events=[])
    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        await run(row)
    finally:
        sys.setprofile(previous)
    return {"runtime_modules": len(modules), "events": row.events}


async def measure(
    adapter: Adapter, package: str, *, tool: bool, width: int, iterations: int, warmup: int,
) -> Facts:
    script = Script("tool" if tool else "reply")
    async with adapter.agent(script) as run:
        if warmup:
            await _batch(run, script, warmup, width)
        gc.collect()
        result = await _batch(run, script, iterations, width)
        # A fixed, separate batch (one request per lane), independent of iteration count.
        gc.collect()
        tracemalloc.start()
        try:
            await _batch(run, script, width, width)
            result["peak_bytes"] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if width == 1:
            result["path"] = await _path(run, package)
    return result


def latency(values_ns: list[int]) -> dict[str, float]:
    """Median and nearest-rank p95 in microseconds. No fabricated sub-samples."""
    ordered = sorted(values_ns)
    return {
        "p50": round(median(ordered) / 1000, 3),
        "p95": round(ordered[ceil(0.95 * len(ordered)) - 1] / 1000, 3),
    }


def combine(trials: list[Facts]) -> Facts:
    """Pool individual latencies; compute throughput from total work / total wall time."""
    total = [value for trial in trials for value in trial["total_ns"]]
    first = [value for trial in trials for value in trial["first_ns"]]
    elapsed = sum(trial["elapsed_ns"] for trial in trials)
    return {
        "requests": len(total), "elapsed_ns": elapsed,
        "first_us": latency(first), "total_us": latency(total),
        "requests_per_s": round(len(total) * 1e9 / elapsed, 2),
        "peak_batch_bytes": median(trial["peak_bytes"] for trial in trials),
        "peak_active": max(trial["peak_active"] for trial in trials),
        "model_calls": sum(trial["model_calls"] for trial in trials),
        "executions": sum(trial["executions"] for trial in trials),
        "trial_elapsed_ns": [trial["elapsed_ns"] for trial in trials],
        "trial_p50_us": [latency(trial["total_ns"])["p50"] for trial in trials],
    }

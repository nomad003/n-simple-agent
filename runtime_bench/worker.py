"""Child process. Only this process imports the selected runtime and calls its public API."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

from .checks import Facts, check, matches
from .measure import measure
from .workload import Adapter, Sample, Script


async def _run(
    legacy: str | None, *, iterations: int, concurrency: int, warmup: int, checks: bool,
) -> Facts:
    package = "runtime" if legacy else "agent_runtime"
    if legacy:
        sys.path.insert(0, legacy)
    start = perf_counter_ns()
    adapter: Adapter = import_module("runtime_bench.legacy" if legacy else "runtime_bench.current")
    result: Facts = {}
    if iterations:
        row, script = Sample(), Script("reply")
        async with adapter.agent(script) as run:
            await run(row)
            result["startup_ns"] = perf_counter_ns() - start
        if not matches(row, False) or script.calls != 1 or script.closed != 1:
            raise RuntimeError("startup request failed")
        timings = {}
        for name in ("reply", "tool"):
            for width in dict.fromkeys((1, concurrency)):
                timings[f"{name}/{width}"] = await measure(
                    adapter, package, tool=name == "tool", width=width,
                    iterations=iterations, warmup=warmup,
                )
        result["timings"] = timings
    if checks:
        result["behavior"] = await check(adapter)
    root = Path(legacy) if legacy else Path(__file__).resolve().parents[1]
    source = sys.modules[package].__file__
    if not source or not Path(source).resolve().is_relative_to(root / package):
        raise RuntimeError("wrong runtime imported; discarding measurements")
    return result


def main() -> None:
    # -B prevents writes. Also ignore pre-existing caches in either checkout.
    sys.pycache_prefix = str(Path.cwd() / "no-cache")
    logging.disable(logging.CRITICAL)
    result = asyncio.run(_run(**json.load(sys.stdin)))
    print(json.dumps(result, allow_nan=False))

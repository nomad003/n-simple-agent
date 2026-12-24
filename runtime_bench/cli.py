"""Run offline checks and isolated Agent microbenchmarks, optionally against a trusted checkout."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .checks import Facts
from .report import ROOT, inventory, report, summarize, text

_BOOTSTRAP = (
    "import sys; sys.path.insert(0,sys.argv[1]); "
    "from runtime_bench.worker import main; main()"
)


def _worker(legacy: Path | None, settings: Facts, *, checks: bool) -> Facts:
    request = {
        "legacy": str(legacy) if legacy else None, "checks": checks,
        "iterations": settings["iterations"], "warmup": settings["warmup"],
        "concurrency": settings["concurrency"],
    }
    # Don't inherit model keys, user settings, Python paths or the caller's working directory.
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "PATH") if key in os.environ}
    with TemporaryDirectory(prefix="agent-bench-worker-") as directory:
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-S", "-X", "utf8", "-c", _BOOTSTRAP, str(ROOT)],
            input=json.dumps(request), cwd=directory, capture_output=True, encoding="utf-8",
            env=dict(env, TEMP=directory, TMP=directory, TMPDIR=directory),
            timeout=180 + (settings["iterations"] + settings["warmup"]) * 0.04, check=False,
        )
    if result.returncode:
        values = result.stderr.strip().splitlines()
        detail = values[-1] if values else str(result.returncode)
        name = "legacy" if legacy else "next"
        raise RuntimeError(f"{name} worker failed: {detail}")
    response: Facts = json.loads(result.stdout)
    return response


def run(settings: Facts, legacy: Path | None = None) -> Facts:
    sources: dict[str, Path | None] = {"next": None}
    if legacy is not None:
        sources["legacy"] = legacy.resolve()
    projects = {
        name: inventory(path or ROOT, legacy=path is not None) for name, path in sources.items()
    }
    trials: dict[str, list[Facts]] = {name: [] for name in sources}
    for i in range(settings["repeat"]):
        # Alternate who goes first. Never run competing CPU benchmarks simultaneously.
        order = list(sources) if i % 2 == 0 else list(reversed(sources))
        for name in order:
            trials[name].append(_worker(sources[name], settings, checks=i == 0))
    return report(settings, {key: summarize(projects[key], rows) for key, rows in trials.items()})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-bench", description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--legacy", type=Path, help="Run a trusted agents-runtime 0.4.0 checkout")
    parser.add_argument("--iterations", type=int, default=100, help="Requests per workload/trial")
    parser.add_argument("--warmup", type=int, default=10, help="Untimed requests per workload")
    parser.add_argument("--repeat", type=int, default=3, help="Fresh processes per target")
    parser.add_argument("--concurrency", type=int, default=8, help="Additional width beside serial")
    parser.add_argument("--checks-only", action="store_true", help="Skip performance measurements")
    parser.add_argument("--json", action="store_true", help="Write the versioned report to stdout")
    args = parser.parse_args(argv)
    if not (1 <= args.iterations <= 10_000 and 0 <= args.warmup <= 10_000):
        parser.error("iterations must be 1..10000 and warmup 0..10000")
    if not (1 <= args.concurrency <= 256 and 1 <= args.repeat <= 20):
        parser.error("concurrency must be 1..256 and repeat 1..20")
    settings = {
        "iterations": 0 if args.checks_only else args.iterations,
        "warmup": 0 if args.checks_only else args.warmup,
        "repeat": 1 if args.checks_only else args.repeat,
        "concurrency": 1 if args.checks_only else min(args.concurrency, args.iterations),
    }
    try:
        data = run(settings, args.legacy)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(data, indent=2, allow_nan=False) if args.json else text(data))
    return 0 if data["ok"] else 1

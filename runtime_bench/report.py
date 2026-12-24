"""Collect comparable source facts and combine isolated workers without importing either engine."""
from __future__ import annotations

import os
import platform
import subprocess
import tomllib
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
from statistics import median

from .checks import Facts
from .measure import combine

ROOT = Path(__file__).resolve().parents[1]


def _project(root: Path, *, legacy: bool) -> Facts:
    name = "agents-runtime" if legacy else "ai-agent-runtime-next"
    metadata = root / "pyproject.toml"
    if not legacy and not metadata.is_file():
        dist = distribution(name)
        return {
            "name": name, "version": dist.version, "revision": None, "source": "wheel",
            "dependencies": [dep for dep in dist.requires or [] if "extra ==" not in dep],
        }
    with metadata.open("rb") as file:
        project = tomllib.load(file).get("project", {})
    if project.get("name") != name or (legacy and project.get("version") != "0.4.0"):
        raise ValueError(f"expected a {name} checkout" + (" at version 0.4.0" if legacy else ""))
    revision = None
    if (root / ".git").exists():
        try:
            revision = subprocess.check_output(
                ["git", "--no-optional-locks", "-C", str(root), "rev-parse", "HEAD"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass  # Git metadata is optional in a source archive.
    return {
        "name": name, "version": project["version"], "revision": revision,
        "source": "checkout", "dependencies": project.get("dependencies", []),
    }


def _fingerprint(root: Path, paths: list[Path]) -> str:
    """Identify actual Python sources even for uncommitted changes and installed wheels."""
    digest = sha256()
    for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def inventory(root: Path, *, legacy: bool) -> Facts:
    project = _project(root, legacy=legacy)
    package = "runtime" if legacy else "agent_runtime"
    if not (root / package / "__init__.py").is_file():
        raise ValueError(f"missing {package} package")
    if legacy and not (root / "standalone" / "host.py").is_file():
        raise ValueError("missing legacy standalone host")
    # Count the outer hosts and extensions separately: moving code is not deleting it.
    packages = (package, "standalone", "telemetry") if legacy else (package, "apps", "plugins")
    paths: list[Path] = []
    counts: dict[str, dict[str, int]] = {}
    for name in packages:
        files = list((root / name).rglob("*.py"))
        paths.extend(files)
        counts[name] = {
            "files": len(files), "lines": sum(len(p.read_bytes().splitlines()) for p in files),
        }
    adapter = Path(__file__).with_name("legacy.py" if legacy else "current.py")
    project.update(
        runtime_package=package, runtime_files=counts[package]["files"],
        runtime_lines=counts[package]["lines"], packages=counts,
        adapter_lines=len(adapter.read_bytes().splitlines()),
        source_sha256=_fingerprint(root, paths),
    )
    return project


def summarize(project: Facts, trials: list[Facts]) -> Facts:
    target = {"project": project, "behavior": trials[0]["behavior"]}
    if "timings" in trials[0]:
        startup = [trial["startup_ns"] / 1e6 for trial in trials]
        target["startup_ms"] = {"median": median(startup), "trials": startup}
        target["timings"] = {
            key: combine([trial["timings"][key] for trial in trials])
            for key in trials[0]["timings"]
        }
        target["paths"] = {
            key: timing["path"] for key, timing in trials[0]["timings"].items() if "path" in timing
        }
    return target


def report(settings: Facts, targets: Facts) -> Facts:
    current = targets["next"]["behavior"]
    legacy = targets.get("legacy", {}).get("behavior", {})
    if not current or ("legacy" in targets and current.keys() != legacy.keys()):
        raise ValueError("missing or mismatched behavior probes")
    # The reference is not required to implement new contracts. Harness errors on
    # either side are failures, not silently classified as historical differences.
    ok = all(item["passed"] is True for item in current.values()) and not any(
        "error" in item for item in (*current.values(), *legacy.values())
    )
    ratios = {}
    if legacy and "timings" in targets["next"]:
        for key, timing in targets["next"]["timings"].items():
            reference = targets["legacy"]["timings"][key]
            if timing["requests"] != reference["requests"]:
                raise ValueError("cannot compare workloads with different request counts")
            baseline = timing["total_us"]["p50"]
            if baseline > 0:
                ratios[key] = round(reference["total_us"]["p50"] / baseline, 3)
    return {
        "schema_version": 1, "ok": ok,
        "harness_sha256": _fingerprint(ROOT, list((ROOT / "runtime_bench").glob("*.py"))),
        "environment": {
            "python": platform.python_version(), "implementation": platform.python_implementation(),
            "os": platform.system(), "machine": platform.machine(), "logical_cpus": os.cpu_count(),
        },
        "settings": settings, "targets": targets, "legacy_over_next_p50": ratios,
        "different_checks": [
            name for name in legacy if legacy[name]["passed"] != current[name]["passed"]
        ],
    }


def text(data: Facts) -> str:
    env = data["environment"]
    version = f"{env['implementation']} {env['python']}"
    lines = [f"Offline Agent | {version} | {env['os']} {env['machine']}"]
    settings = data["settings"]
    if settings["iterations"]:
        lines.append(
            f"{settings['repeat']} trials x {settings['iterations']} requests per workload; "
            f"warmup {settings['warmup']}; peak = separate tracemalloc batch"
        )
    for label, target in data["targets"].items():
        info = target["project"]
        revision = (info["revision"] or info["source"])[:12]
        lines.append(f"\n{label}: {info['name']} {info['version']} ({revision})")
        lines.append(
            f"  {info['runtime_package']}/: {info['runtime_files']} files, "
            f"{info['runtime_lines']} lines; required deps: {len(info['dependencies'])}; "
            f"benchmark adapter: {info['adapter_lines']} lines"
        )
        probes = target["behavior"]
        passed = sum(item["passed"] for item in probes.values())
        lines.append(f"  Behavior (next contracts): {passed}/{len(probes)}")
        for name, item in probes.items():
            if not item["passed"]:
                lines.append(f"    {name}: {item}")
        if "timings" not in target:
            continue
        startup = target["startup_ms"]["median"]
        lines.append(f"  Fresh import through first reply (median): {startup:.2f} ms")
        lines.append("  mode/lanes     n   first p50 us   total p50/p95 us     req/s   peak KiB")
        for key, timing in target["timings"].items():
            total = timing["total_us"]
            lines.append(
                f"  {key:12} {timing['requests']:4} {timing['first_us']['p50']:14.2f}"
                f" {total['p50']:9.2f}/{total['p95']:<9.2f} {timing['requests_per_s']:8.1f}"
                f" {timing['peak_batch_bytes'] / 1024:10.1f}"
            )
        for key, path in target["paths"].items():
            lines.append(
                f"  {key}: {path['runtime_modules']} runtime modules, {len(path['events'])} events"
            )
    if "legacy" in data["targets"]:
        differences = ", ".join(data["different_checks"]) or "none"
        lines.append(f"\nDifferent check outcomes: {differences}")
        ratios = data["legacy_over_next_p50"]
        if ratios:
            entries = ", ".join(f"{key} {ratio:.2f}x" for key, ratio in ratios.items())
            lines.append(f"Total latency p50 (legacy / next): {entries}")
    lines.append("Next contracts + harness: " + ("PASS" if data["ok"] else "FAIL"))
    return "\n".join(lines)

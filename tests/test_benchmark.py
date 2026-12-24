"""Exercise the actual offline entry point, not specific speeds or a sibling checkout."""
import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from runtime_bench import cli, current
from runtime_bench.measure import _batch, combine, latency
from runtime_bench.report import ROOT, inventory, report, text
from runtime_bench.workload import Script


class BenchmarkStatsTests(TestCase):
    def test_latency_is_in_microseconds_with_nearest_rank_p95_even_at_small_n(self):
        self.assertEqual(latency([1500]), {"p50": 1.5, "p95": 1.5})
        values = [i * 1000 for i in reversed(range(1, 21))]
        self.assertEqual(latency(values), {"p50": 10.5, "p95": 19.0})

    def test_pool_individual_requests_and_use_wall_time_not_sum_of_latencies(self):
        common = {
            "model_calls": 4, "executions": 2, "peak_active": 2, "first_ns": [200, 300],
        }
        pooled = combine([
            {**common, "elapsed_ns": 10_000, "total_ns": [9000, 8500], "peak_bytes": 900},
            {**common, "elapsed_ns": 30_000, "total_ns": [11000, 29000], "peak_bytes": 1100},
        ])
        self.assertEqual(pooled["requests_per_s"], 100000)
        self.assertEqual(pooled["total_us"], {"p50": 10.0, "p95": 29.0})
        self.assertEqual(pooled["first_us"], {"p50": 0.25, "p95": 0.3})
        self.assertEqual(pooled["peak_batch_bytes"], 1000)
        self.assertEqual(pooled["trial_elapsed_ns"], [10000, 30000])
        self.assertEqual(pooled["trial_p50_us"], [8.75, 20.0])
        self.assertEqual((pooled["model_calls"], pooled["executions"]), (8, 4))

    def test_differences_are_evidence_not_a_requirement_that_legacy_matches_next(self):
        current_ok = {"behavior": {"a": {"passed": True}}}
        old_failed = {"behavior": {"a": {"passed": False}}}
        result = report({}, {"next": current_ok, "legacy": old_failed})
        self.assertTrue(result["ok"])
        self.assertEqual(result["different_checks"], ["a"])
        self.assertFalse(report({}, {"next": old_failed})["ok"])
        old_failed["behavior"]["a"]["error"] = "TimeoutError"
        self.assertFalse(report({}, {"next": current_ok, "legacy": old_failed})["ok"])
        with self.assertRaises(ValueError):
            report({}, {"next": current_ok, "legacy": {"behavior": {}}})
        with self.assertRaises(ValueError):
            report({}, {"next": {"behavior": {}}})

    def test_only_compare_equal_work_and_report_latency_in_the_named_direction(self):
        def target(p50, n):
            return {
                "behavior": {"a": {"passed": True}},
                "timings": {"tool/1": {"requests": n, "total_us": {"p50": p50}}},
            }

        result = report({}, {"next": target(50, 3), "legacy": target(150, 3)})
        self.assertEqual(result["legacy_over_next_p50"], {"tool/1": 3})
        with self.assertRaises(ValueError):
            report({}, {"next": target(50, 4), "legacy": target(150, 3)})

    def test_inventory_counts_real_sources_excluding_tests_and_normalizes_line_endings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text(
                '[project]\nname="agents-runtime"\nversion="0.4.0"\ndependencies=["httpx"]\n',
                encoding="utf-8",
            )
            for name in ("runtime", "standalone", "tests"):
                (root / name).mkdir()
            module = root / "runtime" / "__init__.py"
            module.write_bytes(b"# comment\r\n\r\nx = 1\r\n")
            (root / "standalone" / "host.py").write_bytes(b"raise RuntimeError\n")
            (root / "tests" / "irrelevant.py").write_bytes(b"# excluded\n")
            project = inventory(root, legacy=True)
            self.assertEqual(project["runtime_lines"], 3)
            self.assertEqual(project["runtime_files"], 1)
            self.assertNotIn("tests", project["packages"])
            self.assertEqual(project["dependencies"], ["httpx"])
            module.write_bytes(b"# comment\n\nx = 1\n")
            self.assertEqual(project, inventory(root, legacy=True))
            module.write_bytes(b"# comment\n\nx = 2\n")
            changed = inventory(root, legacy=True)
            self.assertNotEqual(project["source_sha256"], changed["source_sha256"])


class BenchmarkWorkloadTests(IsolatedAsyncioTestCase):
    async def test_dropped_tool_results_cannot_be_counted_as_fast_successes(self):
        script = Script("tool")
        async with current.agent(script) as run:
            async def faulty(row):
                await run(row)
                row.reply = "not the result"

            with self.assertRaisesRegex(RuntimeError, "invalid replies"):
                await _batch(faulty, script, count=4, width=2)
        self.assertEqual(script.executions, 4)
        self.assertEqual(script.calls, script.closed)

    async def test_real_overlap_unique_outputs_and_effect_counts_with_uneven_lanes(self):
        script = Script("tool")
        async with current.agent(script) as run:
            await _batch(run, script, count=1, width=3)
            result = await _batch(run, script, count=7, width=3)
        self.assertEqual(result["peak_active"], 3)
        self.assertEqual(result["executions"], 7)
        self.assertEqual(result["model_calls"], 14)
        self.assertEqual(len(result["first_ns"]), len(result["total_ns"]))
        self.assertEqual(len(result["first_ns"]), 7)
        for first, total in zip(result["first_ns"], result["total_ns"], strict=True):
            self.assertLessEqual(first, total)


class BenchmarkCliTests(TestCase):
    def invoke(self, *args):
        with TemporaryDirectory() as directory:
            env = dict(os.environ, PYTHONPATH=str(ROOT), AGENT_TRACE_FILE="unexpected.jsonl",
                       LLM_API_KEY="do-not-use", AGENT_SESSION_DIR="user-sessions")
            result = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-m", "runtime_bench", *args, "--json"],
                cwd=directory, env=env, timeout=40, capture_output=True, encoding="utf-8",
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("do-not-use", result.stdout + result.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])
            return json.loads(result.stdout)

    def test_checks_only_offline_through_new_hosts_and_reopened_files(self):
        data = self.invoke("--checks-only")
        self.assertTrue(data["ok"])
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(set(data["targets"]), {"next"})
        target = data["targets"]["next"]
        self.assertNotIn("timings", target)
        self.assertNotIn("startup_ms", target)
        self.assertEqual(target["project"]["dependencies"], [])
        probes = target["behavior"]
        self.assertEqual(set(probes), {
            "stream", "tool", "model_error", "observer_error", "task_cancel", "early_close",
            "final_reply", "history_window", "input_budget", "approve_once", "reject",
            "torn_tail", "owner_isolation",
        })
        self.assertTrue(all(row["passed"] for row in probes.values()))
        self.assertEqual(probes["approve_once"]["executions"], [0, 1, 1])
        self.assertEqual(probes["reject"]["executions"], [0, 0, 0])
        self.assertEqual(probes["final_reply"]["persisted"], "committed")
        self.assertEqual(probes["torn_tail"]["history_messages"], 4)
        for key in ("history_window", "input_budget"):
            self.assertEqual(probes[key]["history_messages"], 8)
        recent = ["third", "answer: third", "fourth"]
        self.assertEqual(probes["history_window"]["model_dialogue"], recent)
        self.assertEqual(probes["input_budget"]["model_dialogue"], [
            "second", "answer: second", *recent,
        ])
        self.assertIn("13/13", text(data))

    def test_measurement_excludes_warmup_memory_and_path_probes(self):
        data = self.invoke(
            "--iterations", "5", "--concurrency", "2", "--warmup", "3", "--repeat", "2",
        )
        target = data["targets"]["next"]
        self.assertEqual(len(target["startup_ms"]["trials"]), 2)
        self.assertEqual(set(target["timings"]), {"tool/1", "tool/2", "reply/1", "reply/2"})
        for key, timing in target["timings"].items():
            tool = key.startswith("tool")
            self.assertEqual(timing["requests"], 10)
            self.assertEqual(timing["peak_active"], int(key[-1]))
            self.assertEqual(timing["executions"], 10 if tool else 0)
            self.assertEqual(timing["model_calls"], 20 if tool else 10)
            self.assertGreater(timing["requests_per_s"], 0)
            self.assertGreater(timing["peak_batch_bytes"], 0)
            self.assertEqual(sum(timing["trial_elapsed_ns"]), timing["elapsed_ns"])
            self.assertLessEqual(timing["first_us"]["p50"], timing["total_us"]["p50"])
        self.assertGreater(target["paths"]["reply/1"]["runtime_modules"], 0)
        self.assertIn("ToolResult", target["paths"]["tool/1"]["events"])
        self.assertNotIn("ToolResult", target["paths"]["reply/1"]["events"])
        self.assertIn("req/s", text(data))

    def test_invalid_options_or_wrong_checkout_do_not_launch_workers(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(cli, "_worker") as worker,
            redirect_stderr(io.StringIO()),
        ):
            root = Path(directory)
            (root / "pyproject.toml").write_text(
                '[project]\nname="agents-runtime"\nversion="9"', encoding="utf-8",
            )
            for options in (
                ["--iterations", "0"], ["--warmup", "-1"], ["--repeat", "0"],
                ["--concurrency", "257"], ["--legacy", directory],
            ):
                with self.subTest(options=options), self.assertRaises(SystemExit) as exc:
                    cli.main(options)
                self.assertEqual(exc.exception.code, 2)
            worker.assert_not_called()

    def test_repeat_alternates_targets_and_only_checks_first_trial(self):
        settings = {"iterations": 2, "repeat": 2, "warmup": 0, "concurrency": 1}
        with patch.object(cli, "inventory"), patch.object(cli, "_worker") as worker:
            worker.return_value = {"behavior": {"stream": {"passed": True}}}
            cli.run(settings, ROOT)
            order = [call.args[0] for call in worker.call_args_list]
            self.assertEqual(order, [None, ROOT, ROOT, None])
            self.assertEqual([call.kwargs["checks"] for call in worker.call_args_list], [
                True, True, False, False,
            ])

    def test_worker_does_not_inherit_keys_custom_imports_or_storage_settings(self):
        settings = {"iterations": 0, "repeat": 1, "warmup": 0, "concurrency": 1}
        with (
            patch.dict(os.environ, LLM_API_KEY="private", PYTHONPATH="local",
                       AGENT_SESSION_DIR="business", AGENT_HTTP_TOKEN="token"),
            patch.object(subprocess, "run") as child,
        ):
            child.return_value = subprocess.CompletedProcess([], 0, stdout="{}")
            cli._worker(ROOT, settings, checks=True)
            args = child.call_args.args[0]
            params = child.call_args.kwargs
            self.assertTrue({"-I", "-B", "-S"}.issubset(args))
            for key in ("LLM_API_KEY", "AGENT_HTTP_TOKEN", "PYTHONPATH", "AGENT_SESSION_DIR"):
                self.assertNotIn(key, params["env"])
            self.assertEqual(json.loads(params["input"])["legacy"], str(ROOT))
            self.assertEqual(params["env"]["TMPDIR"], params["cwd"])
            self.assertFalse(Path(params["cwd"]).exists())

    def test_nonzero_status_keeps_a_machine_readable_failure(self):
        out = io.StringIO()
        with patch.object(cli, "run", return_value={"ok": False}), redirect_stdout(out):
            self.assertEqual(cli.main(["--json"]), 1)
        self.assertEqual(json.loads(out.getvalue()), {"ok": False})

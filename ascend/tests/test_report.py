import copy
import json
import tempfile
import unittest
from pathlib import Path

from crystal_ascend.report import ReportError, compare_runs, main, read_run


CONFIG = {
    "device": "npu",
    "backend": "hccl",
    "dtype": "float32",
    "steps": 3,
    "warmup_steps": 1,
    "microbatches": 1,
    "microbatch_size": 4,
    "hidden_size": 8,
    "seed": 7,
    "learning_rate": 0.01,
}


def rank_result(mode, rank):
    return {
        "schema_version": 1,
        "mode": mode,
        "rank": rank,
        "world_size": 2,
        "physical_world_size": 2,
        "sandbox_ranks": [0, 1],
        "run_id": f"{mode}-test",
        "config": copy.deepcopy(CONFIG),
        "provenance": {
            "platform": "Linux", "machine": "aarch64", "torch": "2.10.0", "torch_npu": "2.10.0.post7",
        },
        "steps": [
            {
                "step": step,
                "warmup": step == 0,
                "elapsed_ms": elapsed,
                "checksum": f"{rank + step:064x}",
                "max_memory_allocated_bytes": allocated,
                "max_memory_reserved_bytes": allocated * 2,
                "collectives": [{
                    "op": "send",
                    "direction": "forward",
                    "peer": 1 - rank,
                    "microbatch": 0,
                    "numel": 32,
                    "duration_ms": elapsed / 10,
                }],
            }
            for step, (elapsed, allocated) in enumerate(((1000, 9000), (10, 100), (30, 120)))
        ],
    }


class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.baseline = Path(temporary.name) / "baseline"
        self.replay = Path(temporary.name) / "replay"
        for mode, path in (("baseline", self.baseline), ("replay", self.replay)):
            path.mkdir()
            for rank in (0, 1):
                self.write(path, rank_result(mode, rank))

    @staticmethod
    def write(path, data):
        (path / f"rank_{data['rank']}.json").write_text(json.dumps(data), encoding="utf-8")

    def test_reports_median_p95_and_distinct_warmup_free_memory_peaks(self):
        result = rank_result("replay", 0)
        result["steps"][2]["elapsed_ms"] = 40
        result["steps"][2]["max_memory_reserved_bytes"] = 245
        self.write(self.replay, result)

        report = compare_runs(self.baseline, self.replay)
        zero = report["per_rank"][0]
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["checksum"]["checked_rank_steps"], 6)
        self.assertEqual(zero["step_time_ms"]["median"]["baseline"], 20)
        self.assertEqual(zero["step_time_ms"]["median"]["replay"], 25)
        self.assertEqual(zero["step_time_ms"]["p95"]["baseline"], 29)
        self.assertAlmostEqual(zero["step_time_ms"]["p95"]["replay"], 38.5)
        self.assertEqual(zero["peak_memory_bytes"]["allocated"]["baseline"], 120)
        self.assertEqual(zero["peak_memory_bytes"]["reserved"]["replay"], 245)
        self.assertEqual(zero["collective_p95_ms"][0]["samples"], 2)

    def test_checksum_is_checked_for_every_sandbox_rank_including_warmup(self):
        for rank in (0, 1):
            result = rank_result("replay", rank)
            result["steps"][rank]["checksum"] = "f" * 64
            self.write(self.replay, result)
        report = compare_runs(self.baseline, self.replay)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["checksum"]["mismatches"], [{"rank": 0, "step": 0}, {"rank": 1, "step": 1}])

    def test_missing_rank_or_step_is_rejected(self):
        (self.replay / "rank_1.json").unlink()
        with self.assertRaisesRegex(ReportError, "missing sandbox rank"):
            compare_runs(self.baseline, self.replay)
        result = rank_result("replay", 1)
        result["steps"].pop()
        self.write(self.replay, result)
        with self.assertRaisesRegex(ReportError, "step count"):
            compare_runs(self.baseline, self.replay)

    def test_collective_tensor_shape_change_is_rejected(self):
        result = rank_result("replay", 0)
        result["steps"][1]["collectives"][0]["numel"] = 64
        self.write(self.replay, result)
        with self.assertRaisesRegex(ReportError, "rank 0 step 1 collective sequence or tensor sizes differ"):
            compare_runs(self.baseline, self.replay)

    def test_mixed_run_and_changed_stack_are_rejected(self):
        result = rank_result("replay", 1)
        result["run_id"] = "stale"
        self.write(self.replay, result)
        with self.assertRaisesRegex(ReportError, "inconsistent run_id"):
            read_run(self.replay, "replay")
        result["run_id"] = "replay-test"
        result["provenance"]["torch_npu"] = "2.12.0"
        self.write(self.replay, result)
        with self.assertRaisesRegex(ReportError, "provenance differs"):
            compare_runs(self.baseline, self.replay)

    def test_cpu_has_null_memory_and_missing_metrics_cannot_pass_a_threshold(self):
        for mode, path in (("baseline", self.baseline), ("replay", self.replay)):
            for rank in (0, 1):
                result = rank_result(mode, rank)
                result["config"].update(device="cpu", backend="gloo")
                for step in result["steps"]:
                    step["max_memory_allocated_bytes"] = None
                    step["max_memory_reserved_bytes"] = None
                self.write(path, result)
        report = compare_runs(self.baseline, self.replay, {"memory_allocated": 1.0})
        self.assertEqual(report["status"], "fail")
        self.assertIsNone(report["per_rank"][0]["peak_memory_bytes"]["allocated"]["replay"])
        self.assertEqual(len(report["threshold_failures"]), 2)

    def test_threshold_is_applied_to_each_rank(self):
        slow = rank_result("replay", 1)
        for step in slow["steps"]:
            step["elapsed_ms"] *= 1.2
        self.write(self.replay, slow)
        output = self.baseline.parent / "summary.json"
        code = main([str(self.baseline), str(self.replay), "--max-median-error-pct", "10", "--output", str(output)])
        self.assertEqual(code, 1)
        report = json.loads(output.read_text())
        self.assertEqual(len(report["threshold_failures"]), 1)
        self.assertEqual(report["threshold_failures"][0]["rank"], 1)
        self.assertAlmostEqual(report["threshold_failures"][0]["relative_error_pct"], 20)

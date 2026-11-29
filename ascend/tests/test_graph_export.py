"""Verify the PP2 converter against the graph and group readers shipped upstream."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from crystal_ascend.graph_export import export_graph, load_bundle
from crystalllm.planning import CrystalGSpanId, DependencyType


def write_run(directory, world_size=2):
    directory.mkdir()
    for rank in range(world_size):
        sending = rank % 2 == 0
        steps = []
        for index in (0, 1):
            spans = [
                {"kind": "communication", "name": "send" if sending else "recv",
                 "microbatch": 0, "direction": "forward", "peer": rank ^ 1,
                 "start_ms": .1, "duration_ms": .2},
                {"kind": "compute", "name": "model", "microbatch": 0,
                 "start_ms": .3, "duration_ms": .4, "device_duration_ms": .31},
                {"kind": "communication", "name": "recv" if sending else "send",
                 "microbatch": 0, "direction": "backward", "peer": rank ^ 1,
                 "start_ms": .75, "duration_ms": .2},
            ]
            collectives = [
                {"op": event["name"], "direction": event["direction"], "peer": event["peer"],
                 "microbatch": 0, "numel": 8, "duration_ms": event["duration_ms"]}
                for event in spans if event["kind"] == "communication"
            ]
            steps.append({
                "step": index, "warmup": index == 0, "elapsed_ms": 1,
                "spans": spans, "collectives": collectives, "checksum": "0" * 64,
                "max_memory_allocated_bytes": None, "max_memory_reserved_bytes": None,
            })
        result = {
            "rank": rank, "world_size": world_size, "physical_world_size": world_size,
            "sandbox_ranks": list(range(0, world_size, 2)), "schema_version": 1,
            "mode": "capture", "run_id": "roundtrip",
            "provenance": {"torch": "cpu", "platform": "test", "machine": "test"},
            "config": {"device": "cpu", "backend": "gloo", "dtype": "float32", "steps": 2,
                       "warmup_steps": 1, "microbatches": 1, "microbatch_size": 1,
                       "hidden_size": 8, "seed": 1, "learning_rate": .01},
            "steps": steps,
        }
        (directory / f"rank_{rank}.json").write_text(json.dumps(result), encoding="utf-8")


class ExportTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "upstream's graph bundle reader imports torch")
    def test_upstream_reader_recovers_rank_durations_groups_and_global_comm_indices(self):
        for world_size in (2, 4):
            with self.subTest(world_size=world_size), TemporaryDirectory() as directory:
                run, output = Path(directory) / "run", Path(directory) / "output"
                write_run(run, world_size)
                export_graph(run, output)
                bundle = load_bundle(output)
                self.assertEqual(set(bundle.step_graphs), {0, 1})
                for step, graph in bundle.step_graphs.items():
                    self.assertEqual(set(graph.ranks), set(range(world_size)))
                    self.assertEqual(graph.channels, {
                        f"0_{rank}:{rank+1}": [rank, rank + 1] for rank in range(0, world_size, 2)
                    })
                    for rank, data in graph.ranks.items():
                        self.assertEqual(sum(s.duration_ns for s in data.spans.values()), 1_000_000)
                        self.assertEqual(data.spans[CrystalGSpanId("_proc", 1)].duration_ns, 400_000)
                        for comm in range(2 * step, 2 * step + 2):
                            self.assertEqual(bundle.step_of_trace_comm_index(rank, comm), step)
                            self.assertEqual(data.spans[CrystalGSpanId("_comm", comm)].duration_ns, 200_000)
                    paired = {(dep.v1.rank, dep.v2.rank, dep.v1.span_id, dep.v2.span_id)
                              for dep in graph.dependencies if dep.dep_type is DependencyType.BIDIRECT}
                    self.assertEqual(paired, {
                        (rank, rank + 1, CrystalGSpanId("_comm", comm), CrystalGSpanId("_comm", comm))
                        for rank in range(0, world_size, 2) for comm in range(2 * step, 2 * step + 2)
                    })

    def test_invalid_spans_leave_no_export(self):
        for field, value, expected in (
            ("start_ms", .25, "overlaps"),
            ("peer", 2, "exchange"),
            ("direction", "forward", "exchange"),
            ("microbatch", 2, "microbatch"),
            ("kind", "async", "unknown"),
        ):
            with self.subTest(field=field), TemporaryDirectory() as directory:
                run, output = Path(directory) / "run", Path(directory) / "output"
                write_run(run)
                path = run / "rank_1.json"
                result = json.loads(path.read_text(encoding="utf-8"))
                result["steps"][0]["spans"][-1][field] = value
                path.write_text(json.dumps(result), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, expected):
                    export_graph(run, output)
                self.assertFalse(output.exists())

    def test_missing_rank_cannot_replace_existing_bundle(self):
        with TemporaryDirectory() as directory:
            run, output = Path(directory) / "run", Path(directory) / "output"
            write_run(run)
            export_graph(run, output)
            metadata = (output / "bundle.json").read_bytes()
            (run / "rank_1.json").unlink()
            with self.assertRaises(FileExistsError):
                export_graph(run, output)
            self.assertEqual((output / "bundle.json").read_bytes(), metadata)
            with self.assertRaises(ValueError):
                export_graph(run, Path(directory) / "partial")
            self.assertFalse((Path(directory) / "partial").exists())


if __name__ == "__main__":
    unittest.main()

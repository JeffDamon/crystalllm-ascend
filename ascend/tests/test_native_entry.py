"""Exercise the original run entry with a user script and a rank-compressed SUM."""

import gzip
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]


def _launch(mode, workers, directory, *, collectives="sum", expected_error=None):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    env = os.environ | {
        "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "USE_LIBUV": "0",
        "OMP_NUM_THREADS": "1", "WORLD_SIZE": str(workers), "LOCAL_WORLD_SIZE": str(workers),
        "PYTHONPATH": os.pathsep.join([str(ROOT / "crystalllm" / "src"), str(ROOT / "ascend")]),
    }
    command = [
        sys.executable, "-m", "crystalllm.entry.run", "--backend", "gloo", mode,
        "--collectives", collectives,
        "--train-script-path", str(directory / "train.py"), "--timeout-seconds", "30",
        "--nproc-per-node", str(workers), "--trace-dir", str(directory / "trace"), "--", str(directory),
    ]
    children = []
    try:
        for rank in range(workers):
            child = subprocess.Popen(command, env=env | {"RANK": str(rank), "LOCAL_RANK": str(rank)},
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            children.append(child)
        logs = []
        for child in children:
            output, _ = child.communicate(timeout=70)
            logs.append(output.decode(errors="replace"))
        if expected_error is None:
            assert all(child.returncode == 0 for child in children), logs
        else:
            assert all(child.returncode != 0 for child in children), logs
            assert any(expected_error in log for log in logs), logs
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_native_entry_preserves_training_script_results(tmp_path):
    (tmp_path / "config.py").write_text("STEPS = 2\n", encoding="utf-8")
    (tmp_path / "train.py").write_text(textwrap.dedent("""\
        import json
        from pathlib import Path
        import sys
        import torch
        from config import STEPS
        from crystalllm.integration.native import get_training_context

        ctx = get_training_context()
        weight = torch.tensor([1.0], device=ctx.device)
        for _ in range(STEPS):
            gradient = weight * (ctx.rank + 1)
            ctx.all_reduce(gradient)
            weight -= 0.25 * gradient / ctx.logical_world_size
        out = Path(sys.argv[1]) / f"{ctx.mode}-{ctx.rank}.json"
        out.write_text(json.dumps([ctx.logical_world_size, ctx.physical_world_size, weight.item()]))
        sys.exit(0)
        """), encoding="utf-8")
    for mode, world in [("baseline", 3), ("capture", 3), ("emulate", 2)]:
        _launch(mode, world, tmp_path)
        ranks = 1 if mode == "emulate" else 3
        files = sorted(tmp_path.glob(f"{mode}-*.json"))
        assert len(files) == ranks
        assert all(json.loads(p.read_text()) == [3, world, 0.25] for p in files)


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_upstream_profile_writer_matches_reader_with_test_events(tmp_path, monkeypatch):
    # Only the event clock is a test double. Exercise the actual graph, trace
    # and profiler on a one-participant SUM, including the upstream read path.
    dist = torch.distributed
    monkeypatch.syspath_prepend(str(ROOT / "crystalllm" / "src"))
    from crystalllm.integration.native import TrainingContext
    from crystalllm.integration.native_profile import profile_training
    from crystalllm.replay.graph_bundle import CrystalGraphBundle
    from crystalllm.replay.parser import CrystalTraceParser
    from crystalllm.runtime.context import CrystalRuntimeContext
    from crystalllm.torch.c10d_trace import CrystalC10DTracer

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def elapsed_time(self, other):
            return 0.125

    for cls in (CrystalRuntimeContext, CrystalC10DTracer):
        monkeypatch.setattr(cls, "_instance", None)
        monkeypatch.setattr(cls, "_initialized", False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: True, Event=Event,
                                                     synchronize=lambda: None), raising=False)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "gloo-store"), 1), rank=0, world_size=1)
    try:
        training = TrainingContext("baseline", 0, 1, 1, torch.device("cpu"), dist.all_reduce)
        directory = tmp_path / "profile"
        with profile_training(training, directory) as ctx:
            for _ in range(2):
                with ctx.step():
                    ctx.all_reduce(torch.ones(3))
    finally:
        dist.destroy_process_group()
    trace = CrystalTraceParser(str(directory / "trace" / "trace_0.log.gz"))
    assert len(trace.comm_groups_ordered_list) == 1
    reductions = [entry.info for entry in trace.replay_ops_ordered_list if entry.type.name == "COMM"]
    assert [op.trace_comm_index for op in reductions] == [0, 1]
    assert all(op.c10d_func_name == "all_reduce" and op.input_shape == [3] for op in reductions)
    with gzip.open(directory / "runtime_profiler" / "runtime_profiler_0.json.gz", "rt") as stream:
        timed_steps = json.load(stream)
    assert all(step["comm"] == {"0": [125_000]} for step in timed_steps.values())
    bundle = CrystalGraphBundle.load(
        graph_dir=str(directory / "graph"), trace_dir=str(directory / "trace"),
        profiler_dir=str(directory / "runtime_profiler"), pp_rank_stride=1,
        sandbox_ranks=[0], world_size=1, own_rank=0,
    )
    assert sorted(bundle.step_graphs) == [1, 2]


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_one_trace_mixes_sums_and_sparse_token_routing(tmp_path):
    script = tmp_path / "train.py"
    script.write_text(textwrap.dedent("""\
        from pathlib import Path
        import sys
        import torch
        from crystalllm.integration.native import get_training_context
        ctx = get_training_context()
        matrix = [[0, 2, 0, 1], [1, 0, 3, 0], [2, 0, 0, 1], [0, 1, 2, 0]]
        sends = matrix[ctx.rank]
        recvs = [row[ctx.rank] for row in matrix]
        x = torch.tensor([ctx.rank + 1.0])
        ctx.all_reduce(x)
        assert x.item() == 10
        send = torch.tensor([ctx.rank * 100 + dest * 10 + k for dest, n in enumerate(sends)
                             for k in range(n)], dtype=torch.float32).reshape(-1, 1)
        recv = torch.empty(sum(recvs), 1)
        ctx.all_to_all_single(recv, send, output_split_sizes=recvs, input_split_sizes=sends)
        expected = [src * 100 + ctx.rank * 10 + k for src, n in enumerate(recvs) for k in range(n)]
        assert recv[:, 0].tolist() == expected
        ctx.all_reduce(recv.sum())
        (Path(sys.argv[1]) / f"ok-{ctx.mode}-{ctx.rank}").touch()
        """), encoding="utf-8")
    for mode, workers in [("baseline", 4), ("capture", 4), ("emulate", 3)]:
        _launch(mode, workers, tmp_path, collectives="mixed")
        assert len(list(tmp_path.glob(f"ok-{mode}-*"))) == (workers - 1 if mode == "emulate" else workers)
    manifest = json.loads((tmp_path / "trace" / "collective_trace.json").read_text())
    assert [op["kind"] for op in manifest["operations"]] == ["sum", "all_to_all_single", "sum"]
    script.write_text(script.read_text().replace("ctx.all_reduce(x)", "ctx.all_to_all_single(x, x)"), encoding="utf-8")
    _launch("emulate", 3, tmp_path, collectives="mixed", expected_error="unexpected all_to_all_single")

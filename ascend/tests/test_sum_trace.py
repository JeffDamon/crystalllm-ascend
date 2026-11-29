"""Exercise the opt-in SUM API using real local CPU/Gloo process groups."""

from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")

from crystal_ascend.sum_trace import MANIFEST, SumTrace, SumTraceError


def _operand(rank, step):
    row = torch.arange(6, dtype=torch.float32).view(2, 3)
    if step:
        return (row + (rank + 1) / 10).T
    return torch.tensor((rank + 1) / 10, dtype=torch.float32)


def _worker(directory, scenario):
    dist = torch.distributed
    dist.init_process_group("gloo", timeout=timedelta(seconds=15))
    rank = dist.get_rank()
    try:
        factory = SumTrace.capture if scenario.startswith("capture") else SumTrace.replay
        with factory(directory) as trace:
            if trace.is_proxy:
                trace.run_proxy()
            else:
                for step in range(2):
                    if scenario in ("capture_short", "replay_short") and rank == 0 and step == 1:
                        break
                    tensor = _operand(rank, step)
                    if scenario == "replay_shape" and rank == 0 and step == 1:
                        tensor = tensor.reshape(2, 3)
                    if scenario == "replay_operand" and rank == 0 and step == 1:
                        tensor.add_(1)
                    if step and scenario == "replay":
                        assert not tensor.is_contiguous()
                    assert trace.all_reduce(tensor) is None
                    if scenario in ("capture", "replay"):
                        expected = sum(_operand(logical_rank, step) for logical_rank in range(3))
                        torch.testing.assert_close(tensor, expected, rtol=1e-5, atol=1e-6)
        print(f"rank={rank}: completed {scenario}", flush=True)
    except SumTraceError as exc:
        print(f"rank={rank}: trace validation error: {exc}", flush=True)
        return 2
    finally:
        dist.destroy_process_group()
    return 0


def _launch(directory, scenario, size, success=True):
    source = Path(__file__).resolve().parents[1]
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    env = os.environ.copy()
    env.update({
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "WORLD_SIZE": str(size),
        "USE_LIBUV": "0",
        "OMP_NUM_THREADS": "1",
    })
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH"))))
    command = [sys.executable, __file__, str(directory), scenario]
    children = []
    try:
        for rank in range(size):
            children.append(subprocess.Popen(
                command,
                env=env | {"RANK": str(rank)},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ))
        results = []
        for child in children:
            output, _ = child.communicate(timeout=45)
            log = output.decode(errors="replace")
            assert child.returncode == (0 if success else 2), log
            results.append(log)
        return results
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate()


def test_gloo_capture_and_smaller_world_replay(tmp_path):
    directory = tmp_path / "trace"
    _launch(directory, "capture", 3)
    metadata = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    assert metadata["logical_world_size"] == 3
    assert metadata["shapes"] == [[], [3, 2]]
    _launch(directory, "replay", 2)

    for scenario, reason in (
        ("replay_short", "call count differs"),
        ("replay_shape", "differs from capture"),
        ("replay_operand", "operand mismatch"),
    ):
        logs = _launch(directory, scenario, 2, success=False)
        assert reason in logs[0]
        assert "rejected by physical ranks [0]" in logs[1]


def test_incomplete_capture_does_not_publish_a_manifest(tmp_path):
    directory = tmp_path / "partial"
    logs = _launch(directory, "capture_short", 3, success=False)
    assert all("rank call count, phase, or tensor shape differs" in log for log in logs)
    assert not (directory / MANIFEST).exists()


if __name__ == "__main__":
    raise SystemExit(_worker(Path(sys.argv[1]), sys.argv[2]))

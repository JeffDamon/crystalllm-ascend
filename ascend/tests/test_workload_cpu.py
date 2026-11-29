import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires the Gloo backend")


def _launch(mode, path, ranks=2, *, output_dir=None, expected_error=None):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    source = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "WORLD_SIZE": str(ranks), "USE_LIBUV": "0", "OMP_NUM_THREADS": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH"))))
    command = [sys.executable, "-m"]
    if mode == "compact":
        command.append("crystal_ascend.compact_pp")
    else:
        command.extend([
            "crystal_ascend.workload", mode, "--device", "cpu", "--steps", "3", "--warmup-steps", "1",
            "--microbatches", "2", "--microbatch-size", "4", "--hidden-size", "16",
        ])
    command.extend([
        "--timeout-seconds", "15", "--trace-dir", str(path / "trace"),
        "--output-dir", str(path / (output_dir or mode)),
    ])
    children = []
    try:
        for rank in map(str, range(ranks)):
            children.append(subprocess.Popen(command, env=env | {"RANK": rank, "LOCAL_RANK": rank}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
        output = []
        for child in children:
            out, _ = child.communicate(timeout=45)
            message = out.decode(errors="replace")
            if expected_error is None:
                assert child.returncode == 0, message
            output.append(message)
        if expected_error is not None:
            assert any(child.returncode != 0 for child in children), output
            assert any(expected_error in message for message in output), output
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate()


def _result(path, mode, rank):
    return json.loads((path / mode / f"rank_{rank}.json").read_text(encoding="utf-8"))


def test_gloo_pp2_capture_replay_preserves_all_step_checksums(tmp_path):
    for mode in ("baseline", "capture", "replay"):
        _launch(mode, tmp_path)
    for rank in range(2):
        baseline = _result(tmp_path, "baseline", rank)
        capture = _result(tmp_path, "capture", rank)
        replay = _result(tmp_path, "replay", rank)
        assert replay["capture_run_id"] == capture["run_id"]
        expected = [step["checksum"] for step in baseline["steps"]]
        assert len(set(expected)) == 3
        assert [step["checksum"] for step in capture["steps"]] == expected
        assert [step["checksum"] for step in replay["steps"]] == expected
        for step in replay["steps"]:
            expected_ops = ["send", "recv"] if rank == 0 else ["recv", "send"]
            assert [op["op"] for op in step["collectives"]] == expected_ops * 2
            assert set(op["peer"] for op in step["collectives"]) == {rank ^ 1}


def test_gloo_compact_replay_maps_four_logical_to_three_physical(tmp_path):
    _launch("baseline", tmp_path, ranks=4)
    _launch("capture", tmp_path, ranks=4)
    _launch("compact", tmp_path, ranks=3)
    summary = json.loads((tmp_path / "compact" / "compact_run.json").read_text(encoding="utf-8"))
    assert (summary["logical_world_size"], summary["physical_world_size"]) == (4, 3)
    assert summary["checksums_verified"] is True
    for logical_rank in (0, 2):
        compact = json.loads((tmp_path / "compact" / f"sandbox_{logical_rank}.json").read_text(encoding="utf-8"))
        assert compact["logical_rank"] == logical_rank
        assert compact["physical_rank"] == logical_rank // 2
        assert compact["checksums_verified"] is True
        checksums = [step["checksum"] for step in compact["steps"]]
        assert checksums == [step["checksum"] for step in _result(tmp_path, "baseline", logical_rank)["steps"]]
        assert checksums == [step["checksum"] for step in _result(tmp_path, "capture", logical_rank)["steps"]]
    assistant = json.loads((tmp_path / "compact" / "assistant_2.json").read_text(encoding="utf-8"))
    assert assistant["logical_ranks"] == [1, 3]
    assert [pair["assistant_logical_rank"] for pair in assistant["steps"][0]["partners"]] == [1, 3]

    fingerprints_path = tmp_path / "trace" / summary["capture_run_id"] / "sandbox_2.json"
    fingerprints = json.loads(fingerprints_path.read_text(encoding="utf-8"))
    fingerprints["steps"][-1] = "0" * 64
    fingerprints_path.write_text(json.dumps(fingerprints), encoding="utf-8")
    _launch("compact", tmp_path, ranks=3, output_dir="compact-corrupt", expected_error="sandbox rank 2 step 2: execution checksum differs from capture")
    assert not (tmp_path / "compact-corrupt" / "compact_run.json").exists()

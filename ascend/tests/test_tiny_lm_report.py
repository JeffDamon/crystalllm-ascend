"""Check independent validation of every post-update LM parameter."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch


script = Path(__file__).resolve().parents[1] / "examples" / "compare_tiny_lm.py"
spec = importlib.util.spec_from_file_location("compare_tiny_lm", script)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def create_run(root, mode, physical, train_ranks):
    for rank in range(train_ranks):
        directory = root / f"rank_{rank}"
        directory.mkdir(parents=True)
        metrics = {
            "format": 1, "mode": mode, "rank": rank, "logical_world_size": 3, "physical_world_size": physical,
            "device_type": "cpu", "torch_version": "test", "parameter_count": 2,
            "config": {"steps": 2, "warmup_steps": 1},
            "steps": [{"step": i, "local_loss": 1.0, "global_loss": 1.0, "wall_ms": 2.0} for i in range(2)],
        }
        (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        for step in range(2):
            torch.save(torch.tensor([0.5, 0.25]), directory / f"parameters_{step}.pt")


def test_matches_all_steps_and_detects_single_changed_weight(tmp_path):
    base, replay = tmp_path / "base", tmp_path / "replay"
    create_run(base, "baseline", 3, 3)
    create_run(replay, "emulate", 2, 1)
    assert report.compare(base, replay, atol=1e-6, rtol=1e-5)["status"] == "pass"
    torch.save(torch.tensor([0.5, 0.3]), replay / "rank_0" / "parameters_1.pt")
    result = report.compare(base, replay, atol=1e-6, rtol=1e-5)
    assert result["status"] == "fail"
    assert [step["mismatched_weights"] for step in result["steps"]] == [0, 1]
    assert result["steady_state"][0]["wall_time_ratio"] == 1.0
    (base / "rank_2").rename(base / "absent")
    with pytest.raises(ValueError, match="rank directories"):
        report.compare(base, replay, atol=1e-6, rtol=1e-5)

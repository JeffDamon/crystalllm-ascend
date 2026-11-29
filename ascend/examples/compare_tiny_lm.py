"""Compare every surviving tiny LM or MoE rank and optimizer step with a baseline."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch


def read_metrics(root):
    metrics = {}
    for rank_dir in root.glob("rank_*"):
        rank = int(rank_dir.name.removeprefix("rank_"))
        data = json.loads((rank_dir / "metrics.json").read_text(encoding="utf-8"))
        if data["format"] != 1 or data["rank"] != rank or rank in metrics:
            raise ValueError(f"rank identification mismatch in {rank_dir}")
        metrics[rank] = data
    if 0 not in metrics:
        raise ValueError(f"no rank zero in {root}")
    return metrics


def load_snapshot(root, rank, step, parameter_count, field="parameters"):
    value = torch.load(root / f"rank_{rank}" / f"{field}_{step}.pt", weights_only=True, map_location="cpu")
    if (not isinstance(value, torch.Tensor) or value.shape != (parameter_count,) or value.dtype != torch.float32
            or not torch.isfinite(value).all()):
        raise ValueError(f"invalid {field} at rank {rank}, step {step} in {root}")
    return value


def compare(reference_path, result_path, *, atol, rtol):
    reference = read_metrics(reference_path)
    actual = read_metrics(result_path)
    a, b = reference[0], actual[0]
    logical, physical = a["logical_world_size"], b["physical_world_size"]
    if a["mode"] != "baseline" or a["physical_world_size"] != logical or b["mode"] not in {"capture", "emulate"}:
        raise ValueError("expected baseline and capture/emulate runs")
    if not (2 <= physical < logical if b["mode"] == "emulate" else physical == logical):
        raise ValueError("physical rank count is inconsistent with run mode")
    sandbox_count = physical - 1 if b["mode"] == "emulate" else physical
    if set(reference) != set(range(logical)) or set(actual) != set(range(sandbox_count)):
        raise ValueError("missing or unexpected rank directories")
    shared = ("logical_world_size", "device_type", "torch_version", "parameter_count", "config")
    for runs, first in ((reference, a), (actual, b)):
        for run in runs.values():
            if any(run[key] != a[key] for key in shared):
                raise ValueError("model, software, corpus or logical configuration differs")
            if run["mode"] != first["mode"] or run["physical_world_size"] != first["physical_world_size"]:
                raise ValueError("inconsistent run metadata")
            if len(run["steps"]) != a["config"]["steps"]:
                raise ValueError("missing optimizer steps")
    rows = []
    rank_reports = []
    passed = True
    losses = ("local_loss",) if a["config"].get("loss_scope") == "local" else ("local_loss", "global_loss")
    check_gradients = a["config"].get("check_gradients", False)
    for rank in sorted(actual):
        base_times, run_times = [], []
        for index, (expected, measured) in enumerate(zip(reference[rank]["steps"], actual[rank]["steps"])):
            if measured["step"] != index or expected["step"] != index:
                raise ValueError("unordered optimizer steps")
            if not all(math.isfinite(row[key]) for row in (expected, measured)
                       for key in (*losses, "wall_ms")):
                raise ValueError("non-finite loss or wall time")
            if min(expected["wall_ms"], measured["wall_ms"]) <= 0:
                raise ValueError("step wall time must be positive")
            ref = load_snapshot(reference_path, rank, index, a["parameter_count"])
            value = load_snapshot(result_path, rank, index, a["parameter_count"])
            mismatches = int((~torch.isclose(value, ref, atol=atol, rtol=rtol)).sum())
            loss_ok = all(abs(measured[k] - expected[k]) <= atol + rtol * abs(expected[k]) for k in losses)
            passed = passed and mismatches == 0 and loss_ok
            row = {"rank": rank, "step": index, "loss_match": loss_ok,
                   "max_abs_parameter_error": (value - ref).abs().max().item(), "mismatched_weights": mismatches,
                   "reference_wall_ms": expected["wall_ms"], "actual_wall_ms": measured["wall_ms"]}
            for key in losses:
                row[f"reference_{key}"] = expected[key]
                row[f"actual_{key}"] = measured[key]
            if check_gradients:
                ref_grad = load_snapshot(reference_path, rank, index, a["parameter_count"], "gradients")
                grad = load_snapshot(result_path, rank, index, a["parameter_count"], "gradients")
                row["max_abs_gradient_error"] = (grad - ref_grad).abs().max().item()
                row["mismatched_gradients"] = int((~torch.isclose(grad, ref_grad, atol=atol, rtol=rtol)).sum())
                # Check both routing directions against the baseline routing matrix.
                peers = [reference[peer]["steps"][index]["send"][rank] for peer in range(logical)]
                row["routing_match"] = measured["send"] == expected["send"] and measured["receive"] == expected["receive"] == peers
                passed = passed and row["mismatched_gradients"] == 0 and row["routing_match"]
            rows.append(row)
            if index >= a["config"]["warmup_steps"]:
                base_times.append(expected["wall_ms"])
                run_times.append(measured["wall_ms"])
        baseline_median, actual_median = statistics.median(base_times), statistics.median(run_times)
        rank_reports.append({"rank": rank, "baseline_median_ms": baseline_median, "actual_median_ms": actual_median,
                             "wall_time_ratio": actual_median / baseline_median})
    return {"status": "pass" if passed else "fail", "mode": b["mode"], "device_type": a["device_type"],
            "logical_world_size": logical, "physical_world_size": physical, "sandbox_count": sandbox_count,
            "parameters_per_rank": a["parameter_count"], "atol": atol, "rtol": rtol,
            "checked_rank_steps": len(rows), "steady_state": rank_reports, "steps": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not all(v >= 0 and math.isfinite(v) for v in (args.atol, args.rtol)):
        parser.error("tolerances must be finite and nonnegative")
    report = compare(args.baseline, args.result, atol=args.atol, rtol=args.rtol)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

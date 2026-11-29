"""Validate and compare CrystalLLM Ascend per-rank measurements."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
RANK_FILE = re.compile(r"rank_(0|[1-9]\d*)\.json")
CHECKSUM = re.compile(r"[0-9a-fA-F]{64}")
THRESHOLD_OPTIONS = {
    "median": "--max-median-error-pct",
    "p95": "--max-p95-error-pct",
    "memory_allocated": "--max-memory-allocated-error-pct",
    "memory_reserved": "--max-memory-reserved-error-pct",
    "collective_p95": "--max-collective-p95-error-pct",
}


class ReportError(ValueError):
    """The paired runs cannot be compared."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReportError(message)


def _is_int(value: Any, lower: int = 0) -> bool:
    return type(value) is int and value >= lower


def _is_measurement(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _json_object(entries: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in entries:
        _require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _not_a_number(value: str) -> None:
    raise ReportError(f"invalid JSON number {value}")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _validate_config(config: Any) -> None:
    _require(isinstance(config, dict), "config must be an object")
    for key in ("device", "backend", "dtype"):
        _require(isinstance(config.get(key), str) and bool(config[key]), f"invalid config.{key}")
    for key in ("steps", "microbatches", "microbatch_size", "hidden_size"):
        _require(_is_int(config.get(key), 1), f"invalid config.{key}")
    _require(_is_int(config.get("seed")) and config["seed"] < 2**63, "invalid config.seed")
    rate = config.get("learning_rate")
    _require(_is_measurement(rate) and rate > 0, "invalid config.learning_rate")
    _require(
        _is_int(config.get("warmup_steps")) and config["warmup_steps"] < config["steps"],
        "config.warmup_steps must leave at least one measured step",
    )


def _collective_key(event: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(event[key] for key in ("op", "direction", "peer", "microbatch", "numel"))


def _validate_step(step: Any, index: int, rank: int, world_size: int, config: dict) -> None:
    prefix = f"step {index}"
    _require(isinstance(step, dict), f"{prefix} must be an object")
    _require(type(step.get("step")) is int and step["step"] == index, f"{prefix} is missing or out of order")
    _require(step.get("warmup") is (index < config["warmup_steps"]), f"{prefix} has an inconsistent warmup flag")
    _require(
        _is_measurement(step.get("elapsed_ms")) and step["elapsed_ms"] > 0,
        f"{prefix} must have a positive elapsed_ms",
    )
    checksum = step.get("checksum")
    _require(isinstance(checksum, str) and CHECKSUM.fullmatch(checksum) is not None, f"{prefix} has an invalid SHA-256 checksum")

    memory_fields = ("max_memory_allocated_bytes", "max_memory_reserved_bytes")
    _require(all(key in step for key in memory_fields), f"{prefix} has missing memory metrics")
    allocated, reserved = (step[key] for key in memory_fields)
    if allocated is None or reserved is None:
        _require(allocated is None and reserved is None, f"{prefix} must provide both memory metrics together")
        _require(config["device"] == "cpu", f"{prefix} has no NPU memory measurements")
    else:
        _require(config["device"] != "cpu", f"{prefix} must report null memory metrics on CPU")
        _require(
            _is_int(allocated) and _is_int(reserved) and reserved >= allocated,
            f"{prefix} must have nonnegative allocated and reserved peaks with reserved >= allocated",
        )

    events = step.get("collectives", [])
    _require(isinstance(events, list), f"{prefix}.collectives must be a list")
    for event_index, event in enumerate(events):
        label = f"{prefix} collective {event_index}"
        _require(isinstance(event, dict), f"{label} must be an object")
        for key in ("op", "direction"):
            _require(isinstance(event.get(key), str) and bool(event[key]), f"{label} has invalid {key}")
        _require(
            _is_int(event.get("peer")) and event["peer"] < world_size and event["peer"] != rank,
            f"{label} has an invalid logical peer",
        )
        _require(
            _is_int(event.get("microbatch")) and event["microbatch"] < config["microbatches"],
            f"{label} has an invalid microbatch index",
        )
        _require(_is_int(event.get("numel"), 1), f"{label} has an invalid tensor size")
        _require(_is_measurement(event.get("duration_ms")), f"{label} has an invalid duration_ms")


def _validate_rank(result: Any, mode: str, filename_rank: int) -> None:
    _require(isinstance(result, dict), "rank result must be an object")
    _require(type(result.get("schema_version")) is int and result["schema_version"] == SCHEMA_VERSION, "unsupported schema version")
    _require(result.get("mode") == mode, f"expected mode {mode!r}")
    _require(_is_int(result.get("rank")) and result["rank"] == filename_rank, "rank does not match filename")
    world_size = result.get("world_size")
    _require(_is_int(world_size, 1) and filename_rank < world_size, "invalid logical world size or rank")
    if "physical_world_size" in result:
        count = result["physical_world_size"]
        _require(_is_int(count, 1) and count <= world_size, "invalid physical world size")
    sandbox = result.get("sandbox_ranks")
    _require(isinstance(sandbox, list) and bool(sandbox), "sandbox_ranks must be a nonempty list")
    _require(all(_is_int(rank) and rank < world_size for rank in sandbox), "invalid sandbox rank")
    _require(sandbox == sorted(set(sandbox)), "sandbox ranks must be unique and in ascending order")
    _require(isinstance(result.get("run_id"), str) and bool(result["run_id"].strip()), "missing run_id")
    if "capture_run_id" in result:
        capture = result["capture_run_id"]
        _require(isinstance(capture, str) and bool(capture.strip()), "invalid capture_run_id")
    config = result.get("config")
    _validate_config(config)
    provenance = result.get("provenance")
    _require(isinstance(provenance, dict), "missing run provenance")
    fields = ("platform", "machine", "torch")
    if config["device"] == "npu":
        fields += ("torch_npu",)
    for field in fields:
        value = provenance.get(field)
        _require(isinstance(value, str) and bool(value.strip()), f"missing provenance.{field}")
    steps = result.get("steps")
    _require(isinstance(steps, list) and len(steps) == config["steps"], "step count does not match config")
    for index, step in enumerate(steps):
        _validate_step(step, index, filename_rank, world_size, config)
    _canonical_json(result)


def read_run(directory: str | Path, mode: str) -> dict[int, dict]:
    """Read and validate all rank result files for a single invocation."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ReportError(f"{mode} directory does not exist: {directory}")
    results = {}
    for file in sorted(directory.glob("rank_*.json")):
        match = RANK_FILE.fullmatch(file.name)
        _require(match is not None, f"{mode} contains an invalid rank filename: {file.name}")
        rank = int(match.group(1))
        try:
            with file.open(encoding="utf-8") as handle:
                result = json.load(handle, object_pairs_hook=_json_object, parse_constant=_not_a_number)
            _validate_rank(result, mode, rank)
        except (OSError, ValueError, RecursionError) as error:
            raise ReportError(f"{mode} {file.name}: {error}") from error
        results[rank] = result
    _require(bool(results), f"{mode} has no rank_*.json files")
    first = next(iter(results.values()))
    for rank, result in results.items():
        for field in ("run_id", "capture_run_id", "world_size", "physical_world_size", "sandbox_ranks", "config"):
            _require(
                _canonical_json(result.get(field)) == _canonical_json(first.get(field)),
                f"{mode} rank {rank} has inconsistent {field}",
            )
    missing = sorted(set(first["sandbox_ranks"]) - results.keys())
    _require(not missing, f"{mode} missing sandbox rank results {missing}")
    if mode == "baseline":
        _require(first["world_size"] == len(results), "baseline must contain every logical rank result")
    count = first.get("physical_world_size")
    _require(count is None or count == len(results), f"{mode} file count does not match physical_world_size")
    return results


def percentile(values: list[float], fraction: float) -> float:
    """Interpolate at index (sample count - 1) × fraction."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _difference(baseline: int | float | None, replay: int | float | None) -> dict[str, Any]:
    delta = None if baseline is None or replay is None else replay - baseline
    relative = None
    if delta is not None and baseline:
        try:
            relative = 100 * (delta / baseline)
        except (OverflowError, ZeroDivisionError):
            relative = None
        if relative is not None and not math.isfinite(relative):
            relative = None
    elif delta == 0:
        relative = 0.0
    return {
        "baseline": baseline,
        "replay": replay,
        "delta": delta,
        "relative_error_pct": relative,
    }


def _peak(steps: list[dict], field: str) -> int | None:
    values = [step[field] for step in steps]
    _require(all(value is None for value in values) or all(value is not None for value in values), f"inconsistent availability of {field} within a rank")
    return None if values[0] is None else max(values)


def _compare_rank(baseline: dict, replay: dict) -> tuple[dict, list[int]]:
    rank = baseline["rank"]
    _require(
        _canonical_json(baseline["provenance"]) == _canonical_json(replay["provenance"]),
        f"rank {rank} provenance differs between baseline and replay",
    )
    mismatches = []
    durations: dict[tuple[str, str], tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for base_step, replay_step in zip(baseline["steps"], replay["steps"]):
        step = base_step["step"]
        if base_step["checksum"].lower() != replay_step["checksum"].lower():
            mismatches.append(step)
        base_events = base_step.get("collectives", [])
        replay_events = replay_step.get("collectives", [])
        _require(
            list(map(_collective_key, base_events)) == list(map(_collective_key, replay_events)),
            f"rank {rank} step {step} collective sequence or tensor sizes differ",
        )
        if not base_step["warmup"]:
            for first, second in zip(base_events, replay_events):
                base_durations, replay_durations = durations[first["op"], first["direction"]]
                base_durations.append(first["duration_ms"])
                replay_durations.append(second["duration_ms"])
    base = [step for step in baseline["steps"] if not step["warmup"]]
    other = [step for step in replay["steps"] if not step["warmup"]]
    base_time = [step["elapsed_ms"] for step in base]
    replay_time = [step["elapsed_ms"] for step in other]

    memory = {}
    for metric in ("allocated", "reserved"):
        field = f"max_memory_{metric}_bytes"
        base_peak, replay_peak = _peak(base, field), _peak(other, field)
        _require((base_peak is None) == (replay_peak is None), f"rank {rank} inconsistent availability of {field}")
        memory[metric] = _difference(base_peak, replay_peak)

    return {
        "rank": rank,
        "measured_steps": len(base),
        "step_time_ms": {
            "median": _difference(statistics.median(base_time), statistics.median(replay_time)),
            "p95": _difference(percentile(base_time, 0.95), percentile(replay_time, 0.95)),
        },
        "peak_memory_bytes": memory,
        "collective_p95_ms": [
            {
                "op": op,
                "direction": direction,
                "samples": len(first),
                **_difference(percentile(first, 0.95), percentile(second, 0.95)),
            }
            for (op, direction), (first, second) in sorted(durations.items())
        ],
    }, mismatches


def _thresholds(rank_report: dict, thresholds: Mapping[str, float]) -> list[dict]:
    timings = rank_report["step_time_ms"]
    memory = rank_report["peak_memory_bytes"]
    rows = {
        "median": [timings["median"]],
        "p95": [timings["p95"]],
        "memory_allocated": [memory["allocated"]],
        "memory_reserved": [memory["reserved"]],
        "collective_p95": rank_report["collective_p95_ms"],
    }
    failures = []
    for metric, limit in thresholds.items():
        for row in rows[metric] or [{}]:
            error = row.get("relative_error_pct")
            if error is None or abs(error) > limit:
                failures.append({
                    "rank": rank_report["rank"],
                    "metric": metric,
                    "limit_pct": limit,
                    "relative_error_pct": error,
                    **{key: row[key] for key in ("op", "direction") if key in row},
                })
    return failures


def compare_runs(
    baseline_directory: str | Path,
    replay_directory: str | Path,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Check each sandbox rank and step, then summarize paired timings and memory."""
    limits = dict(thresholds or {})
    for metric, limit in limits.items():
        _require(metric in THRESHOLD_OPTIONS and _is_measurement(limit), f"invalid acceptance threshold {metric!r}")
    baseline = read_run(baseline_directory, "baseline")
    replay = read_run(replay_directory, "replay")
    base_run, replay_run = next(iter(baseline.values())), next(iter(replay.values()))
    for field in ("world_size", "sandbox_ranks", "config"):
        _require(
            _canonical_json(base_run[field]) == _canonical_json(replay_run[field]),
            f"baseline and replay disagree on {field}",
        )
    sandbox_ranks = base_run["sandbox_ranks"]
    rank_reports = []
    failures = []
    checksum_mismatches = []
    for rank in sandbox_ranks:
        rank_report, mismatch_steps = _compare_rank(baseline[rank], replay[rank])
        rank_reports.append(rank_report)
        checksum_mismatches.extend({"rank": rank, "step": step} for step in mismatch_steps)
        failures.extend(_thresholds(rank_report, limits))
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "fail" if checksum_mismatches or failures else "pass",
        "logical_world_size": base_run["world_size"],
        "sandbox_ranks": sandbox_ranks,
        "config": base_run["config"],
        "runs": {
            mode: {
                "run_id": run["run_id"],
                "capture_run_id": run.get("capture_run_id"),
                "physical_world_size": len(data),
                "sandbox_provenance": {rank: data[rank]["provenance"] for rank in sandbox_ranks},
            }
            for mode, run, data in (("baseline", base_run, baseline), ("replay", replay_run, replay))
        },
        "checksum": {
            "checked_rank_steps": len(sandbox_ranks) * base_run["config"]["steps"],
            "mismatches": checksum_mismatches,
        },
        "timing_basis": {
            "step": "per-rank wall time",
            "communication": "per-rank wall time including waiting and synchronization",
            "p95": "linear interpolation",
        },
        "thresholds_pct": limits,
        "threshold_failures": failures,
        "per_rank": rank_reports,
    }


def _threshold_argument(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative finite percent")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="directory with baseline rank_*.json files")
    parser.add_argument("replay", type=Path, help="directory with replay rank_*.json files")
    parser.add_argument("--output", type=Path, help="write the JSON report to this file")
    for metric, option in THRESHOLD_OPTIONS.items():
        parser.add_argument(option, dest=metric, type=_threshold_argument)
    args = parser.parse_args(argv)
    limits = {name: getattr(args, name) for name in THRESHOLD_OPTIONS if getattr(args, name) is not None}
    try:
        report = compare_runs(args.baseline, args.replay, limits)
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            if args.output.resolve().parent in (args.baseline.resolve(), args.replay.resolve()) and RANK_FILE.fullmatch(args.output.name):
                raise ReportError("report output would overwrite a rank result")
            args.output.write_text(output, encoding="utf-8")
    except (ReportError, OSError) as error:
        parser.exit(2, f"report error: {error}\n")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

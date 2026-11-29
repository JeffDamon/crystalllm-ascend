"""Replay several independent PP2 partners on fewer physical assistant ranks."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist

from . import workload
from .workload_trace import CaptureReader, load_sandbox_checksums, read_manifest, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", required=True, type=Path, help="Completed PP2 capture directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="Shared directory for compact replay results")
    parser.add_argument("--timeout-seconds", type=int, default=180)
    args = parser.parse_args(argv)
    if args.timeout_seconds < 1:
        parser.error("--timeout-seconds must be positive")
    return args


def _workload_args(args, config):
    command = [
        "replay", "--trace-dir", str(args.trace_dir), "--output-dir", str(args.output_dir),
        "--timeout-seconds", str(args.timeout_seconds),
    ]
    for key in ("device", "dtype", "steps", "warmup_steps", "microbatches", "microbatch_size", "hidden_size", "seed", "learning_rate"):
        command.extend(("--" + key.replace("_", "-"), str(config[key])))
    return workload.parse_args(command)


def _placement(logical_world, physical_world):
    sandbox_count = logical_world // 2
    assistant_count = physical_world - sandbox_count
    if sandbox_count < 2:
        raise ValueError("compact replay requires at least two captured PP2 pairs")
    if not 1 <= assistant_count < sandbox_count:
        raise ValueError(f"a {logical_world}-rank capture needs {sandbox_count} sandboxes and 1 to {sandbox_count - 1} physical assistants")
    return [
        {"sandbox_logical_rank": 2 * pair, "sandbox_physical_rank": pair,
         "assistant_logical_rank": 2 * pair + 1,
         "assistant_physical_rank": sandbox_count + pair % assistant_count}
        for pair in range(sandbox_count)
    ]


def _assistant_steps(args, runtime, partners, capture_id, config):
    shape = (args.microbatch_size, args.hidden_size)
    payload_size = args.microbatch_size * args.hidden_size * torch.empty((), dtype=runtime.dtype).element_size()
    steps = []
    with ExitStack() as stack:
        readers = {
            pair["assistant_logical_rank"]: stack.enter_context(
                CaptureReader(args.trace_dir, capture_id, pair["assistant_logical_rank"], config, payload_size)
            )
            for pair in partners
        }
        for step in range(args.steps):
            records = {
                rank: workload._replay_step_inputs(reader, step, args.microbatches, shape, runtime)
                for rank, reader in readers.items()
            }
            recv_buffers = {
                rank: [torch.empty(shape, device=runtime.device, dtype=runtime.dtype) for _ in range(args.microbatches)]
                for rank in readers
            }
            runtime.synchronize()
            dist.barrier()
            runtime.synchronize()
            began = perf_counter_ns()
            spans = {
                pair["assistant_logical_rank"]: workload.StepSpans(
                    runtime, pair["sandbox_physical_rank"], logical_peer=pair["sandbox_logical_rank"], started=began,
                )
                for pair in partners
            }
            for microbatch in range(args.microbatches):
                for rank, recorder in spans.items():
                    workload._assistant_microbatch(
                        args, runtime, None, recv_buffers[rank][microbatch], microbatch, recorder, records[rank][microbatch],
                    )
            elapsed_ms = (perf_counter_ns() - began) / 1_000_000
            for rank, buffer_list in recv_buffers.items():
                for microbatch, activation in enumerate(buffer_list):
                    workload._validate_activation(workload._tensor_bytes(activation), records[rank][microbatch][0], rank, step, microbatch)
            steps.append({
                "step": step, "warmup": step < args.warmup_steps, "elapsed_ms": elapsed_ms,
                "partners": [
                    {"assistant_logical_rank": rank, "collectives": recorder.collectives, "spans": recorder.spans}
                    for rank, recorder in spans.items()
                ],
            })
            del records, recv_buffers, buffer_list, activation
    return steps


def run(args):
    physical_rank = workload._rank_from_env("RANK")
    physical_world = workload._rank_from_env("WORLD_SIZE")
    local_rank = workload._rank_from_env("LOCAL_RANK")
    if physical_rank >= physical_world:
        raise ValueError("RANK must be less than WORLD_SIZE")
    manifest = read_manifest(args.trace_dir)
    logical_world = manifest["world_size"]
    placement = _placement(logical_world, physical_world)
    capture_config = manifest["config"]
    capture_id = manifest["run_id"]
    model_args = _workload_args(args, capture_config)
    runtime = workload.DeviceRuntime(model_args.device, model_args.dtype, local_rank)
    if workload._config(model_args, runtime) != capture_config:
        raise ValueError("the capture configuration cannot be reproduced in this runtime")

    is_sandbox = physical_rank < len(placement)
    sandbox = placement[physical_rank] if is_sandbox else None
    if is_sandbox:
        result_path = args.output_dir / f"sandbox_{sandbox['sandbox_logical_rank']}.json"
    else:
        result_path = args.output_dir / f"assistant_{physical_rank}.json"
    if result_path.exists() or (args.output_dir / "compact_run.json").exists():
        raise ValueError(f"this compact replay output already exists in {args.output_dir}; use a fresh --output-dir")

    dist.init_process_group(backend=runtime.backend, timeout=timedelta(seconds=args.timeout_seconds))
    try:
        run_id = workload._shared_run_id(runtime, physical_rank)
        summary = {
            "schema_version": 1, "mode": "compact_pp_replay", "run_id": run_id, "capture_run_id": capture_id,
            "logical_world_size": logical_world, "physical_world_size": physical_world,
            "placement": placement, "config": capture_config,
        }
        if is_sandbox:
            logical_rank = sandbox["sandbox_logical_rank"]
            expected = load_sandbox_checksums(args.trace_dir, capture_id, logical_rank, model_args.steps)
            steps = workload._run_steps(
                model_args, runtime, logical_rank, None, None,
                physical_peer=sandbox["assistant_physical_rank"], expected_checksums=expected,
            )
            role = {"role": "sandbox", "logical_rank": logical_rank, "checksums_verified": True}
        else:
            partners = [pair for pair in placement if pair["assistant_physical_rank"] == physical_rank]
            steps = _assistant_steps(model_args, runtime, partners, capture_id, capture_config)
            role = {"role": "assistant", "logical_ranks": [pair["assistant_logical_rank"] for pair in partners]}
        # Ensure every rank has validated its trace trajectory before reporting success.
        dist.barrier()
        write_json(result_path, summary | role | {"physical_rank": physical_rank, "provenance": runtime.provenance, "steps": steps})
        dist.barrier()
        if physical_rank == 0:
            write_json(args.output_dir / "compact_run.json", summary | {"checksums_verified": True})
        print(f"compact PP replay physical rank {physical_rank}: wrote {result_path}", flush=True)
    finally:
        dist.destroy_process_group()


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()

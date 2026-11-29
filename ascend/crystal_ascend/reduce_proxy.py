"""Capture a real SUM and replay its missing operands through one physical peer.

The compressed run uses an ordinary physical process group. It preserves the
sum for these bounded integer-valued FP32 inputs. Its timing describes the
physical group, including its chosen collective algorithm.
"""
import argparse
import hashlib
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from .workload_trace import write_json

FORMAT = "crystalllm-ascend/sum-v1"


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def operand(rank, step, numel, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed + step * 1_000_003 + rank)
    return torch.randint(-8, 9, (numel,), generator=generator, dtype=torch.int32).float()


def init_backend(device_type):
    if device_type == "npu":
        import torch_npu  # noqa: F401 -- registers the HCCL backend

        local_rank = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(local_rank)
        device = torch.device("npu", local_rank)
        backend = "hccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(backend, timeout=timedelta(minutes=3))
    return device


def timed_sum(tensor):
    # This barrier is outside the timed interval. Device copy, proxy packing,
    # SHA checks and file I/O are also outside it.
    dist.barrier()
    if tensor.device.type == "npu":
        torch.npu.synchronize()
    start = time.perf_counter_ns()
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    if tensor.device.type == "npu":
        torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / 1e6


def payload_path(trace, rank, step):
    return trace / f"rank-{rank}" / f"step-{step}.pt"


def capture(args, device, rank, world):
    if not 3 <= world <= 1_000_000:
        raise ValueError("Capture needs at least three logical ranks and at most one million.")
    if rank == 0:
        args.trace_dir.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    (args.trace_dir / f"rank-{rank}").mkdir()
    steps = []
    for step in range(args.steps):
        numel = args.sizes[step % len(args.sizes)]
        host = operand(rank, step, numel, args.seed)
        torch.save(host, payload_path(args.trace_dir, rank, step))
        tensor = host.to(device, copy=True)
        duration = timed_sum(tensor)
        if rank == 0:
            steps.append({"numel": numel, "expected_sha256": digest(tensor), "rank0_collective_ms": duration})
    dist.barrier()
    if rank == 0:
        manifest = {
            "format": FORMAT, "reduction": "sum", "dtype": "float32", "logical_world_size": world,
            "seed": args.seed, "device_type": device.type, "steps": steps,
        }
        write_json(args.trace_dir / "manifest.json", manifest)
        print(f"Captured {len(steps)} SUMs from {world} physical ranks.")


def replay(args, device, rank, world):
    manifest = json.loads((args.trace_dir / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["format"], manifest["dtype"], manifest["reduction"], manifest["device_type"]) != (
        FORMAT, "float32", "sum", device.type
    ):
        raise ValueError("Incompatible SUM trace or device.")
    logical = manifest["logical_world_size"]
    if not 2 <= world < logical:
        raise ValueError(f"Replay requires 2 <= physical world size < captured world size ({logical}).")
    if not manifest["steps"]:
        raise ValueError("Empty SUM trace.")
    if rank == 0 and args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(args.output)
    proxy = world - 1
    records = []
    for step, reference in enumerate(manifest["steps"]):
        numel = reference["numel"]
        if rank == proxy:
            host = torch.zeros(numel, dtype=torch.float32)
            for logical_rank in range(proxy, logical):
                item = torch.load(payload_path(args.trace_dir, logical_rank, step),
                                  weights_only=True, map_location="cpu")
                if not isinstance(item, torch.Tensor) or item.shape != (numel,) or item.dtype != host.dtype:
                    raise ValueError(f"Unexpected operand shape or dtype for rank {logical_rank}, step {step}")
                host.add_(item)
        else:
            host = operand(rank, step, numel, manifest["seed"])
        tensor = host.to(device, copy=True)
        duration = timed_sum(tensor)
        if digest(tensor) != reference["expected_sha256"]:
            raise ValueError(f"SUM mismatch on physical rank {rank}, step {step}")
        if rank == 0:
            records.append({
                "step": step, "numel": numel, "capture_ms": reference["rank0_collective_ms"],
                "replay_ms": duration, "sha256": reference["expected_sha256"],
            })
    dist.barrier()
    if rank == 0:
        result = {
            "format": FORMAT, "logical_ranks": logical, "physical_ranks": world,
            "sandbox_ranks": proxy, "virtual_operands": logical - proxy,
            "all_results_matched": True, "rank0_steps": records,
        }
        if args.output:
            write_json(args.output, result)
        print(f"Matched {len(records)} SUMs on every rank: {logical} logical -> {world} physical.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("capture", "replay"):
        p = sub.add_parser(command)
        p.add_argument("--trace-dir", type=Path, required=True)
        p.add_argument("--device", choices=("cpu", "npu"), default="npu")
        if command == "capture":
            p.add_argument("--steps", type=int, default=4)
            p.add_argument("--sizes", type=int, nargs="+", default=[1_024, 65_536])
            p.add_argument("--seed", type=int, default=17)
        else:
            p.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "capture" and (args.steps < 1 or min(args.sizes) < 1):
        parser.error("--steps and every --sizes value must be positive")
    device = init_backend(args.device)
    try:
        action = capture if args.command == "capture" else replay
        action(args, device, dist.get_rank(), dist.get_world_size())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

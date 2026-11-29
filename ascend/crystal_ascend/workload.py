"""Run or replay a two-stage dense training workload under torchrun."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
from hashlib import sha256
import math
import os
from pathlib import Path
import platform
from time import perf_counter_ns, sleep
from uuid import uuid4

import torch
import torch.distributed as dist
from torch import nn

from .workload_trace import (
    CaptureReader, CaptureWriter, MANIFEST, load_manifest, load_sandbox_checksums,
    publish_manifest, write_json, write_sandbox_checksums,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "capture", "replay"))
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), help="Default: bfloat16 on NPU, float32 on CPU")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for this run's per-rank metrics")
    parser.add_argument("--trace-dir", type=Path, help="Shared directory for the capture archives and manifest")
    parser.add_argument("--steps", type=int, default=8, help="Total steps, including warmup")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--microbatches", type=int, default=2)
    parser.add_argument("--microbatch-size", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--timeout-seconds", type=int, default=180, help="Process-group timeout")
    args = parser.parse_args(argv)
    if args.mode != "baseline" and args.trace_dir is None:
        parser.error("--trace-dir is required in capture and replay mode")
    if not 0 <= args.warmup_steps < args.steps:
        parser.error("require 0 <= --warmup-steps < --steps")
    if min(args.microbatches, args.microbatch_size, args.hidden_size, args.timeout_seconds) < 1:
        parser.error("microbatches, microbatch size, hidden size and timeout must be positive")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be a nonnegative signed 64-bit integer")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.dtype is None:
        args.dtype = "bfloat16" if args.device == "npu" else "float32"
    return args


class DeviceRuntime:
    """The device operations needed by this workload, without CUDA dependencies."""

    def __init__(self, name, dtype, local_rank):
        self.dtype = getattr(torch, dtype)
        self.npu = None
        self.backend = "gloo"
        self.device = torch.device("cpu")
        self.provenance = {"platform": platform.system(), "machine": platform.machine(), "torch": str(torch.__version__)}
        if name == "npu":
            try:
                import torch_npu
            except ImportError as error:
                raise RuntimeError("NPU execution requires torch_npu in a compatible CANN environment") from error
            self.npu = torch.npu
            if local_rank >= self.npu.device_count():
                raise ValueError(f"LOCAL_RANK={local_rank} exceeds the visible NPU devices")
            self.device = torch.device(f"npu:{local_rank}")
            self.npu.set_device(self.device)
            self.backend = "hccl"
            self.provenance["torch_npu"] = str(torch_npu.__version__)
            self.provenance["device_model"] = self.npu.get_device_name(self.device)
            get_cann_version = getattr(torch_npu.utils, "get_cann_version", None)
            if get_cann_version is not None:
                for component in ("CANN", "HCCL"):
                    try:
                        version = get_cann_version(module=component)
                    except (RuntimeError, OSError, ValueError):
                        continue
                    if version:
                        self.provenance[component.lower()] = str(version)

    def synchronize(self):
        if self.npu is not None:
            self.npu.synchronize(self.device)

    def reset_peak_memory(self):
        if self.npu is not None:
            self.npu.reset_peak_memory_stats(self.device)

    def peak_memory(self):
        if self.npu is None:
            return None, None
        return self.npu.max_memory_allocated(self.device), self.npu.max_memory_reserved(self.device)

    def start_timing(self):
        if self.npu is None:
            return perf_counter_ns()
        event = self.npu.Event(enable_timing=True)
        event.record()
        return event

    def stop_timing(self, start):
        if self.npu is None:
            return perf_counter_ns() - start
        end = self.npu.Event(enable_timing=True)
        end.record()
        end.synchronize()
        return max(0, round(start.elapsed_time(end) * 1_000_000))


class StepSpans:
    def __init__(self, runtime, peer, *, logical_peer=None, started=None):
        self.runtime = runtime
        self.peer = peer
        self.logical_peer = peer if logical_peer is None else logical_peer
        self.started = perf_counter_ns() if started is None else started
        self.spans = []
        self.collectives = []

    def add(self, kind, name, microbatch, started, **fields):
        duration_ms = (perf_counter_ns() - started) / 1_000_000
        self.spans.append({
            "kind": kind, "name": name, "microbatch": microbatch,
            "start_ms": (started - self.started) / 1_000_000, "duration_ms": duration_ms,
            **fields,
        })
        return duration_ms

    def communicate(self, op, direction, tensor, microbatch):
        started = perf_counter_ns()
        if op == "send":
            dist.send(tensor, dst=self.peer)
        else:
            dist.recv(tensor, src=self.peer)
        self.runtime.synchronize()
        duration_ms = self.add("communication", op, microbatch, started, direction=direction, peer=self.logical_peer)
        self.collectives.append({
            "op": op, "direction": direction, "peer": self.logical_peer, "microbatch": microbatch,
            "numel": tensor.numel(), "duration_ms": duration_ms,
        })


def _rank_from_env(name):
    try:
        value = int(os.environ[name])
        if value >= 0:
            return value
    except (KeyError, ValueError):
        pass
    raise ValueError(f"{name} must be a nonnegative integer supplied by torchrun")


def _shared_run_id(runtime, rank):
    # Broadcast raw values instead of using object collectives, which pickle the ID.
    values = list(uuid4().bytes) if rank == 0 else [0] * 16
    message = torch.tensor(values, device=runtime.device, dtype=torch.int32)
    dist.broadcast(message, src=0)
    return bytes(message.cpu().tolist()).hex()


def _dense_stage(args, runtime, stage):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + stage)
        model = nn.Sequential(
            nn.Linear(args.hidden_size, args.hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(args.hidden_size, args.hidden_size),
        )
    return model.to(device=runtime.device, dtype=runtime.dtype)


def _tensor_bytes(tensor):
    # Viewing bytes first keeps BF16 exact and avoids NumPy's lack of a BF16 dtype.
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def _wait_ns(duration):
    # Sleep for the coarse part and use the final short interval to limit overshoot.
    deadline = perf_counter_ns() + duration
    remaining = deadline - perf_counter_ns()
    if remaining > 250_000:
        sleep((remaining - 250_000) / 1_000_000_000)
    while perf_counter_ns() < deadline:
        pass


def _sandbox_microbatch(runtime, model, inputs, microbatch, spans):
    started = perf_counter_ns()
    activation = model(inputs)
    runtime.synchronize()
    spans.add("compute", "stage0_forward", microbatch, started)
    spans.communicate("send", "forward", activation.detach(), microbatch)
    gradient = torch.empty_like(activation)
    spans.communicate("recv", "backward", gradient, microbatch)
    started = perf_counter_ns()
    activation.backward(gradient)
    runtime.synchronize()
    spans.add("compute", "stage0_backward", microbatch, started)
    return activation.detach(), gradient, None


def _assistant_microbatch(args, runtime, model, activation, microbatch, spans, replay_record):
    spans.communicate("recv", "forward", activation, microbatch)
    started = perf_counter_ns()
    if replay_record is None:
        timer = runtime.start_timing()
        activation.requires_grad_()
        output = model(activation)
        loss = (output.float() - 0.25).square().mean() / args.microbatches
        loss.backward()
        gradient = activation.grad.detach().contiguous()
        compute_ns = runtime.stop_timing(timer)
        timing = {} if runtime.npu is None else {"device_duration_ms": compute_ns / 1_000_000}
        spans.add("compute", "stage1_forward_loss_backward", microbatch, started, **timing)
    else:
        _, compute_ns, gradient = replay_record
        _wait_ns(compute_ns)
        spans.add("replay_delay", "stage1_forward_loss_backward", microbatch, started)
    spans.communicate("send", "backward", gradient, microbatch)
    return activation.detach(), gradient, compute_ns


def _replay_step_inputs(reader, step, count, shape, runtime):
    inputs = []
    for microbatch in range(count):
        activation_hash, duration_ns, payload = reader.read(step, microbatch)
        cpu = torch.frombuffer(bytearray(payload), dtype=runtime.dtype).reshape(shape)
        inputs.append((activation_hash, duration_ns, cpu.to(runtime.device)))
    return inputs


def _config(args, runtime):
    keys = ("device", "dtype", "steps", "warmup_steps", "microbatches", "microbatch_size", "hidden_size", "seed", "learning_rate")
    return {key: getattr(args, key) for key in keys} | {"backend": runtime.backend}


def _validate_activation(activation_bytes, expected_hash, rank, step, microbatch):
    if sha256(activation_bytes).hexdigest() != expected_hash:
        raise ValueError(f"rank {rank} step {step} microbatch {microbatch}: incoming activation differs from capture")


def _run_steps(args, runtime, rank, reader, writer, *, physical_peer=None, expected_checksums=None):
    stage = rank % 2
    peer = rank ^ 1
    physical_peer = peer if physical_peer is None else physical_peer
    shape = (args.microbatch_size, args.hidden_size)
    model = None if stage == 1 and args.mode == "replay" else _dense_stage(args, runtime, stage)
    optimizer = None if model is None else torch.optim.SGD(model.parameters(), lr=args.learning_rate, foreach=False)
    generator = torch.Generator().manual_seed((args.seed + 1009 * (rank // 2)) % (2**64))
    steps = []
    for step in range(args.steps):
        if stage == 0:
            inputs = [torch.randn(shape, generator=generator).to(runtime.device, runtime.dtype) for _ in range(args.microbatches)]
        else:
            inputs = [torch.empty(shape, device=runtime.device, dtype=runtime.dtype) for _ in range(args.microbatches)]
        replay_records = None if reader is None else _replay_step_inputs(reader, step, args.microbatches, shape, runtime)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        # Align steps without charging this coordination or replay-archive I/O to training.
        runtime.synchronize()
        dist.barrier()
        runtime.synchronize()
        runtime.reset_peak_memory()
        spans = StepSpans(runtime, physical_peer, logical_peer=peer)
        outputs = []
        for microbatch, tensor in enumerate(inputs):
            replay_record = None if replay_records is None else replay_records[microbatch]
            if stage == 0:
                result = _sandbox_microbatch(runtime, model, tensor, microbatch, spans)
            else:
                result = _assistant_microbatch(args, runtime, model, tensor, microbatch, spans, replay_record)
            outputs.append(result)
        if optimizer is not None:
            started = perf_counter_ns()
            optimizer.step()
            runtime.synchronize()
            spans.add("compute", "optimizer", None, started)
        elapsed_ms = (perf_counter_ns() - spans.started) / 1_000_000
        max_allocated, max_reserved = runtime.peak_memory()

        checksum = sha256()
        for microbatch, (activation, gradient, compute_ns) in enumerate(outputs):
            activation_bytes = _tensor_bytes(activation)
            gradient_bytes = _tensor_bytes(gradient)
            checksum.update(activation_bytes)
            checksum.update(gradient_bytes)
            if writer is not None:
                writer.write(step, microbatch, activation_bytes, gradient_bytes, compute_ns)
            if replay_records is not None:
                _validate_activation(activation_bytes, replay_records[microbatch][0], rank, step, microbatch)
        if stage == 0:
            for parameter in model.parameters():
                checksum.update(_tensor_bytes(parameter))
        fingerprint = checksum.hexdigest()
        if expected_checksums is not None and fingerprint != expected_checksums[step]:
            raise ValueError(f"sandbox rank {rank} step {step}: execution checksum differs from capture")
        steps.append({
            "step": step, "warmup": step < args.warmup_steps, "elapsed_ms": elapsed_ms,
            "max_memory_allocated_bytes": max_allocated, "max_memory_reserved_bytes": max_reserved,
            "checksum": fingerprint, "collectives": spans.collectives, "spans": spans.spans,
        })
        # Release tensors before preparing the next step and resetting its memory counter.
        del inputs, outputs, result, tensor, activation, gradient, replay_records, replay_record
    return steps


def run(args):
    rank = _rank_from_env("RANK")
    local_rank = _rank_from_env("LOCAL_RANK")
    world_size = _rank_from_env("WORLD_SIZE")
    if world_size < 2 or world_size % 2 or rank >= world_size:
        raise ValueError("the PP2 workload requires an even WORLD_SIZE >= 2 and a valid RANK")

    result_path = args.output_dir / f"rank_{rank}.json"
    if result_path.exists():
        raise ValueError(f"result already exists at {result_path}; choose a fresh --output-dir")
    if args.mode == "capture" and (args.trace_dir / MANIFEST).exists():
        raise ValueError(f"capture already exists in {args.trace_dir}; choose a fresh --trace-dir")
    runtime = DeviceRuntime(args.device, args.dtype, local_rank)
    config = _config(args, runtime)
    capture_run_id = load_manifest(args.trace_dir, world_size, config) if args.mode == "replay" else None
    expected_checksums = None
    if rank % 2 == 0 and args.mode == "replay":
        expected_checksums = load_sandbox_checksums(args.trace_dir, capture_run_id, rank, args.steps)
    dist.init_process_group(backend=runtime.backend, timeout=timedelta(seconds=args.timeout_seconds))
    try:
        run_id = _shared_run_id(runtime, rank)
        reader = nullcontext()
        writer = nullcontext()
        if rank % 2 == 1 and args.mode == "capture":
            writer = CaptureWriter(args.trace_dir, run_id, rank, config)
        if rank % 2 == 1 and args.mode == "replay":
            payload_size = args.microbatch_size * args.hidden_size * torch.empty((), dtype=runtime.dtype).element_size()
            reader = CaptureReader(args.trace_dir, capture_run_id, rank, config, payload_size)
        with reader as trace_reader, writer as trace_writer:
            steps = _run_steps(args, runtime, rank, trace_reader, trace_writer, expected_checksums=expected_checksums)
        if rank % 2 == 0 and args.mode == "capture":
            write_sandbox_checksums(args.trace_dir, run_id, rank, [step["checksum"] for step in steps])
        result = {
            "schema_version": 1, "mode": args.mode, "rank": rank,
            "world_size": world_size, "physical_world_size": world_size,
            "sandbox_ranks": list(range(0, world_size, 2)), "run_id": run_id,
            "config": config, "provenance": runtime.provenance, "steps": steps,
        }
        if capture_run_id is not None:
            result["capture_run_id"] = capture_run_id
        write_json(result_path, result)
        dist.barrier()
        if rank == 0 and args.mode == "capture":
            publish_manifest(args.trace_dir, run_id, world_size, config)
        print(f"{args.mode} rank {rank}: wrote {result_path}", flush=True)
    finally:
        dist.destroy_process_group()


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()

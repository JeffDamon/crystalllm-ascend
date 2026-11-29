"""Launch a Python training script with explicit synchronous default-group SUMs."""

from __future__ import annotations

import argparse
import math
import os
import runpy
import subprocess
import sys
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="crystalllm run", description=__doc__, allow_abbrev=False,
        epilog="Place training-script arguments after --. For multi-node jobs launch this module under torchrun.",
    )
    parser.add_argument("mode", choices=("baseline", "capture", "emulate"))
    parser.add_argument("--backend", required=True, choices=("hccl", "gloo"))
    parser.add_argument("--collectives", choices=("sum", "mixed"), default="sum",
                        help="mixed records FP32 SUMs and variable-split all-to-all in one ordered trace")
    parser.add_argument("--nproc-per-node", type=int, help="local workers (required outside torchrun)")
    parser.add_argument("--train-script-path", required=True, type=Path, help="Python script using get_training_context()")
    parser.add_argument("--trace-dir", type=Path, help="shared capture directory (new for capture)")
    parser.add_argument("--profile-dir", type=Path,
                        help="new directory for upstream graph, c10d trace and NPU event timings (HCCL baseline)")
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--rtol", type=float, default=1e-5, help="FP32 replay comparison relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-6, help="FP32 replay comparison absolute tolerance")
    separator = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:separator])
    args.script_args = argv[separator + 1:]
    args.train_script_path = args.train_script_path.resolve()
    if not args.train_script_path.is_file():
        parser.error("training script does not exist")
    if args.mode != "baseline" and args.trace_dir is None:
        parser.error(f"{args.mode} requires --trace-dir")
    if args.profile_dir is not None and (args.mode != "baseline" or args.backend != "hccl" or args.collectives != "sum"):
        parser.error("--profile-dir requires baseline mode with --backend hccl and --collectives sum")
    if args.nproc_per_node is not None and args.nproc_per_node < 1:
        parser.error("--nproc-per-node must be positive")
    if args.timeout_seconds < 1 or not all(math.isfinite(x) and x >= 0 for x in (args.rtol, args.atol)):
        parser.error("provide a positive timeout and finite nonnegative tolerances")
    if args.trace_dir:
        args.trace_dir = args.trace_dir.resolve()
    return args


def _run_script(args, context):
    from ..integration.native import _current

    token = _current.set(context)
    previous_args = sys.argv
    original_path = sys.path.copy()
    try:
        sys.argv = [str(args.train_script_path), *args.script_args]
        sys.path.insert(0, str(args.train_script_path.parent))
        try:
            runpy.run_path(str(args.train_script_path), run_name="__main__")
        except SystemExit as exc:
            # Scripts often end with sys.exit(main()). Report a zero exit normally
            # so all ranks can close and publish the capture together.
            if exc.code not in (None, 0):
                raise
    finally:
        sys.argv = previous_args
        sys.path[:] = original_path
        _current.reset(token)


def _worker(args):
    import torch
    import torch.distributed as dist

    from ..integration.native import TrainingContext

    if args.backend == "hccl":
        import torch_npu  # noqa: F401 -- registers the NPU device and HCCL backend

        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
    else:
        device = torch.device("cpu")

    def baseline_sum(tensor):
        if tensor.device != device or tensor.dtype != torch.float32 or tensor.layout != torch.strided or not tensor.numel():
            raise ValueError("expected a nonempty strided FP32 tensor on the worker's device")
        with torch.no_grad():
            work = tensor.detach().contiguous()
            dist.all_reduce(work, op=dist.ReduceOp.SUM)
            if not tensor.is_contiguous():
                tensor.copy_(work)

    def baseline_route(output, input, output_split_sizes=None, input_split_sizes=None):
        from crystal_ascend.collective_trace import route_splits

        sends, recvs = route_splits(output, input, output_split_sizes, input_split_sizes, dist.get_world_size(), device)
        dist.all_to_all_single(output, input, output_split_sizes=recvs, input_split_sizes=sends)

    dist.init_process_group(args.backend, timeout=timedelta(seconds=args.timeout_seconds))
    try:
        session = nullcontext(None)
        if args.mode != "baseline":
            from crystal_ascend.sum_trace import SumTrace

            trace_type = SumTrace
            if args.collectives == "mixed":
                from crystal_ascend.collective_trace import CollectiveTrace

                trace_type = CollectiveTrace
            if args.mode == "capture":
                session = trace_type.capture(args.trace_dir, device=device)
            else:
                session = trace_type.replay(args.trace_dir, device=device, rtol=args.rtol, atol=args.atol)
        with session as recording:
            if recording is not None and recording.is_proxy:
                recording.run_proxy()
            else:
                physical = dist.get_world_size()
                operations = {}
                if args.collectives == "mixed":
                    operations["all_to_all_single"] = baseline_route if recording is None else recording.all_to_all_single
                context = TrainingContext(
                    mode=args.mode, rank=dist.get_rank(), device=device, physical_world_size=physical,
                    logical_world_size=physical if recording is None else recording.logical_world_size,
                    all_reduce=baseline_sum if recording is None else recording.all_reduce,
                    **operations,
                )
                if args.profile_dir is None:
                    _run_script(args, context)
                else:
                    from ..integration.native_profile import profile_training

                    with profile_training(context, args.profile_dir.resolve()) as instrumented:
                        _run_script(args, instrumented)
    finally:
        dist.destroy_process_group()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse_args(argv)
    rank_env = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    if any(k in os.environ for k in rank_env):
        if not all(k in os.environ for k in rank_env):
            raise ValueError("incomplete torchrun environment: expected RANK, WORLD_SIZE and LOCAL_RANK")
        local_world = os.environ.get("LOCAL_WORLD_SIZE")
        if args.nproc_per_node is not None and local_world is not None and int(local_world) != args.nproc_per_node:
            raise ValueError("--nproc-per-node disagrees with torchrun LOCAL_WORLD_SIZE")
        _worker(args)
        return 0
    if args.nproc_per_node is None:
        raise SystemExit("provide --nproc-per-node for a local launch, or run this entry under torchrun")
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc-per-node", str(args.nproc_per_node), "--module", "crystalllm.entry.native", *argv,
    ]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())

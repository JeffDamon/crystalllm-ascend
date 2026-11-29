"""Record native training steps using CrystalLLM's graph, c10d trace and runtime profiler."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from ..planning import CrystalGCommPattern, CrystalGCommTasks
from ..runtime import destroy_crystal_runtime, get_context
from ..runtime.profiler import process_group_name
from .native import TrainingContext


@contextmanager
def profile_training(training: TrainingContext, directory: Path):
    """Instrument model step boundaries and synchronous HCCL SUMs on the world group."""
    error = None
    if training.rank == 0:
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            error = exc
    ready = torch.tensor([int(error is None)], dtype=torch.int32, device=training.device)
    dist.broadcast(ready, src=0)
    if ready.item() == 0:
        raise RuntimeError(f"could not create fresh profile directory {directory}") from error

    # These variables configure the legacy graph layout and event recorder.
    # One connection models the explicitly synchronous single-group schedule.
    settings = {
        "CRYSTAL_MODE": "BASELINE", "CRYSTAL_GRAPH_CAPTURING": "true",
        "ENABLE_CRYSTAL_RUNTIME_PROFILER": "true", "ENABLE_CRYSTAL_C10D_TRACE": "true",
        "CRYSTAL_RUNTIME_PROFILER_DEVICE": "npu", "CRYSTAL_GRAPH_MAX_CONNECTIONS": "1",
        "CRYSTAL_ANALYSIS_STEP_START": "1", "CRYSTAL_ANALYSIS_STEP_END": str(sys.maxsize),
        "CRYSTAL_LOG_DIR": str(directory), "CRYSTAL_RUNTIME_PROFILER_DIR": str(directory / "runtime_profiler"),
    }
    previous = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        runtime = get_context()
        group = dist.group.WORLD
        channel = process_group_name(group)
        group_info = {
            "ranks": dist.get_process_group_ranks(group), "backend": str(dist.get_backend(group)),
            "group_name": channel, "group_desc": group.group_desc, "timeout": None,
        }
        runtime.cond_custom_write_c10d_trace("NEW_GROUP", repr(group_info))
        steps = 0
        in_step = False

        @contextmanager
        def step():
            nonlocal steps, in_step
            if in_step:
                raise RuntimeError("nested training steps cannot be profiled")
            runtime.step_start()
            in_step = True
            try:
                yield
            finally:
                in_step = False
                runtime.step_stop()
                steps += 1

        def all_reduce(tensor):
            if not in_step:
                raise RuntimeError("place each profiled SUM inside with ctx.step()")
            runtime.cond_c10d_trace_writer(dist.all_reduce, [tensor], {"async_op": False})
            tasks = CrystalGCommTasks(channel=channel, tasks=[CrystalGCommPattern.SYMM], async_op=False)
            runtime.cond_record_comm_span(runtime.last_trace_comm_index, tasks, async_op=False)
            training.all_reduce(tensor)
            runtime.cond_start_proc_span_after_comm()

        try:
            yield replace(training, all_reduce=all_reduce, step=step)
            if steps == 0:
                raise RuntimeError("no training steps profiled; wrap the training iteration in with ctx.step()")
        finally:
            destroy_crystal_runtime()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

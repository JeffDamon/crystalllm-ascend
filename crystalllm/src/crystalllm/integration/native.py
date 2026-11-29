"""Training-script interface for the native HCCL/Gloo runner."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass

import torch


def _routing_disabled(*args, **kwargs):
    raise RuntimeError("relaunch all phases with --collectives mixed to use all_to_all_single")


@dataclass(frozen=True)
class TrainingContext:
    """Logical training rank and the in-place synchronous FP32 SUM operation.

    Use logical_world_size for loss/gradient scaling and data sharding. PyTorch's
    default process group and torchrun environment describe physical workers.
    """

    mode: str
    rank: int
    logical_world_size: int
    physical_world_size: int
    device: torch.device
    all_reduce: Callable[[torch.Tensor], None]
    step: Callable[[], AbstractContextManager] = nullcontext
    all_to_all_single: Callable[..., None] = _routing_disabled


_current: ContextVar[TrainingContext] = ContextVar("crystalllm_native_training")


def get_training_context() -> TrainingContext:
    """Return this worker's context while the native launcher executes the script."""
    try:
        return _current.get()
    except LookupError as exc:
        raise RuntimeError("launch this script with crystalllm run --backend hccl or gloo") from exc

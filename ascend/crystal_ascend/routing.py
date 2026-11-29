"""Physical all-to-all packing for replay with one proxy and several live ranks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.distributed as dist


def normalize_splits(rows: int, splits: Sequence[int] | None, world: int) -> list[int]:
    """Return the logical rows sent to or received from each peer in rank order."""
    if splits is None or len(splits) == 0:
        if rows % world:
            raise ValueError("equal splits require the first dimension to divide evenly across ranks")
        return [rows // world] * world
    result = list(splits)
    if len(result) != world or any(type(n) is not int or n < 0 for n in result) or sum(result) != rows:
        raise ValueError(f"split sizes must contain {world} nonnegative counts summing to {rows}")
    return result


def _validate_tensor(tensor, device):
    if (not isinstance(tensor, torch.Tensor) or tensor.ndim == 0 or tensor.dtype != torch.float32
            or not tensor.is_contiguous() or tensor.layout != torch.strided or tensor.device != device):
        raise ValueError(f"all-to-all requires a contiguous FP32 tensor with a row dimension on {device}")


@dataclass
class RoutedExchange:
    send: torch.Tensor
    recv: torch.Tensor
    send_counts: list[int]
    recv_counts: list[int]
    # On the proxy, rows from each sandbox are ordered by their logical destination.
    proxy_recv_counts: list[list[int]] | None = None

    def exchange(self, collective=None, verify_proxy_chunk=None) -> None:
        """Run the real reduced-group collective, then optionally verify every live→absent slice."""
        if collective is None:
            collective = dist.all_to_all_single
        collective(self.recv, self.send, output_split_sizes=self.recv_counts, input_split_sizes=self.send_counts)
        if self.proxy_recv_counts is not None and verify_proxy_chunk is not None:
            host = self.recv.detach().cpu()
            first_absent = len(self.proxy_recv_counts)
            start = 0
            for source, counts in enumerate(self.proxy_recv_counts):
                for offset, rows in enumerate(counts):
                    verify_proxy_chunk(source, first_absent + offset, host.narrow(0, start, rows))
                    start += rows


def prepare_compressed_all_to_all(
    output, input, input_splits, output_splits, *, logical_world: int,
    load_input: Callable | None = None, device, rank: int | None = None, physical_world: int | None = None,
) -> RoutedExchange:
    """Plan a single variable-split exchange without communicating.

    The top physical rank represents all missing ranks. Its load_input(r) returns
    (captured CPU input tensor, logical send counts, logical recv counts).
    The caller checks capture metadata globally before executing the returned plan.
    On each live rank, its original output buffer is the physical receive buffer.
    """
    rank = dist.get_rank() if rank is None else rank
    physical_world = dist.get_world_size() if physical_world is None else physical_world
    if not (0 <= rank < physical_world and 2 <= physical_world < logical_world):
        raise ValueError("compressed all-to-all requires 2 <= physical world < logical world")
    device = torch.device(device)
    proxy = physical_world - 1
    if rank != proxy:
        _validate_tensor(input, device)
        _validate_tensor(output, device)
        if input.shape[1:] != output.shape[1:]:
            raise ValueError("input and output row shapes must match")
        sends = normalize_splits(input.shape[0], input_splits, logical_world)
        recvs = normalize_splits(output.shape[0], output_splits, logical_world)
        return RoutedExchange(input.detach(), output.detach(), sends[:proxy] + [sum(sends[proxy:])],
                              recvs[:proxy] + [sum(recvs[proxy:])])

    if load_input is None:
        raise ValueError("proxy needs an archive loader")
    # For each physical destination, concatenate inputs from absent senders in
    # ascending logical source order. Absent→absent traffic stays off the wire.
    pieces = [[] for _ in range(proxy)]
    recv_counts = [[] for _ in range(proxy)]
    row_shape = None
    for logical_rank in range(proxy, logical_world):
        saved, raw_sends, raw_recvs = load_input(logical_rank)
        _validate_tensor(saved, torch.device("cpu"))
        if row_shape is None:
            row_shape = saved.shape[1:]
        elif saved.shape[1:] != row_shape:
            raise ValueError("all recorded ranks must share a row shape")
        sends = normalize_splits(saved.shape[0], raw_sends, logical_world)
        if raw_recvs is None or len(raw_recvs) != logical_world:
            raise ValueError("proxy needs explicit logical receive counts for each recorded rank")
        recvs = normalize_splits(sum(raw_recvs), raw_recvs, logical_world)
        # Do not keep an archived absent→absent suffix alive through its narrow views.
        live_rows = sum(sends[:proxy])
        live_data = saved if live_rows == saved.shape[0] else saved.narrow(0, 0, live_rows).clone()
        offset = 0
        for live in range(proxy):
            pieces[live].append(live_data.narrow(0, offset, sends[live]))
            offset += sends[live]
            recv_counts[live].append(recvs[live])

    send_counts = [sum(part.shape[0] for part in group) for group in pieces] + [0]
    receive_counts = [sum(group) for group in recv_counts] + [0]
    send = torch.cat([part for group in pieces for part in group], dim=0).to(device)
    recv = torch.empty((sum(receive_counts), *row_shape), dtype=torch.float32, device=device)
    return RoutedExchange(send, recv, send_counts, receive_counts, recv_counts)

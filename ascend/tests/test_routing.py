"""Compare the smaller physical routing plan to an analytical logical exchange."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from crystal_ascend.routing import normalize_splits, prepare_compressed_all_to_all


def _part(source, destination, rows):
    # Two feature dimensions ensure split sizes count rows, not elements.
    return torch.arange(6 * rows, dtype=torch.float32).reshape(rows, 2, 3) + 1000 * source + 100 * destination


def _reference(source, matrix):
    sends = matrix[source]
    recvs = [row[source] for row in matrix]
    outgoing = torch.cat([_part(source, dest, n) for dest, n in enumerate(sends)])
    incoming = torch.cat([_part(src, source, n) for src, n in enumerate(recvs)])
    return outgoing, sends, recvs, incoming


def _run(rank, init_url):
    dist.init_process_group("gloo", init_method=init_url, rank=rank, world_size=3, timeout=timedelta(seconds=25))
    try:
        for matrix in (
            [[0, 1, 2, 0, 1], [3, 0, 1, 2, 0], [0, 2, 0, 0, 2], [1, 0, 2, 1, 0], [2, 1, 0, 1, 0]],
            [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 2], [0, 0, 0, 3]],
        ):
            def load(logical):
                return _reference(logical, matrix)[:3]

            def check(source, dest, received):
                torch.testing.assert_close(received, _part(source, dest, matrix[source][dest]), rtol=0, atol=0)

            if rank == 2:
                plan = prepare_compressed_all_to_all(None, None, None, None, logical_world=len(matrix),
                                                     load_input=load, device="cpu")
                plan.exchange(verify_proxy_chunk=check)
            else:
                send, sends, recvs, expected = _reference(rank, matrix)
                recv = torch.empty_like(expected)
                plan = prepare_compressed_all_to_all(recv, send, sends, recvs, logical_world=len(matrix), device="cpu")
                plan.exchange()
                torch.testing.assert_close(recv, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_uneven_routes_across_three_physical_ranks(tmp_path):
    mp.spawn(_run, args=((tmp_path / "rendezvous").as_uri(),), nprocs=3, join=True)


def test_equal_and_invalid_splits():
    assert normalize_splits(6, None, 3) == [2, 2, 2]
    assert normalize_splits(0, [], 3) == [0, 0, 0]
    for splits in (None, [1], [1, 1, 0], [1, -1, 1]):
        with pytest.raises(ValueError):
            normalize_splits(1, splits, 3)

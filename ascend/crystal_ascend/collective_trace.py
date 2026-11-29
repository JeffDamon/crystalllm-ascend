"""Ordered capture and compressed replay of FP32 SUM and variable-split all-to-all."""

from zipfile import ZipFile

import torch
import torch.distributed as dist

from .routing import normalize_splits, prepare_compressed_all_to_all
from .sum_trace import SumTrace, SumTraceError, _Phase, _archive_path, _encode, _member, _read_tensor


def route_splits(output, input, output_splits, input_splits, world, device):
    """Validate the local call, including zero rows and equal-split defaults."""
    for tensor in (output, input):
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or not tensor.is_contiguous()
                or tensor.dtype != torch.float32 or tensor.device != device or tensor.ndim < 1):
            raise ValueError("all_to_all_single requires contiguous FP32 tensors with a row dimension")
    if input.shape[1:] != output.shape[1:] or any(n == 0 for n in input.shape[1:]):
        raise ValueError("all-to-all input and output must have the same nonempty row width")
    return (normalize_splits(input.shape[0], input_splits, world),
            normalize_splits(output.shape[0], output_splits, world))


class CollectiveTrace(SumTrace):
    """A shared operation sequence; each all-to-all records its logical send-count matrix."""

    format = "crystalllm-ascend/collectives-v1"
    manifest_name = "collective_trace.json"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.operations = []

    def _manifest(self):
        return super()._manifest() | {"operations": self.operations}

    def _read_manifest(self):
        manifest = super()._read_manifest()
        operations = manifest.get("operations")
        if not isinstance(operations, list) or len(operations) != len(self.shapes):
            raise SumTraceError("invalid mixed collective sequence")
        for op in operations:
            if op == {"kind": "sum"}:
                continue
            if not isinstance(op, dict) or op.get("kind") != "all_to_all_single":
                raise SumTraceError("unknown operation in mixed collective trace")
            matrix = op.get("send_rows")
            if not isinstance(matrix, list) or len(matrix) != self.logical_world_size or any(
                not isinstance(row, list) or len(row) != self.logical_world_size or
                any(type(count) is not int or not 0 <= count < 2**31 for count in row) for row in matrix
            ):
                raise SumTraceError("invalid all-to-all routing matrix")
        self.operations = operations
        return manifest

    def _begin_operation(self, kind):
        if not self._active or self._failed:
            raise SumTraceError("collective requires an active trace session")
        error = None
        if self.replaying and (self.step >= len(self.operations) or self.operations[self.step]["kind"] != kind):
            error = SumTraceError(f"unexpected {kind} at collective {self.step}")
        self._agree(_Phase.REDUCE, kind, error)

    def all_reduce(self, tensor):
        if self.is_proxy:
            raise SumTraceError("call run_proxy on the assistant")
        self._sum(tensor)

    def _sum(self, tensor):
        self._begin_operation("sum")
        self._all_reduce(tensor)
        if not self.replaying:
            self.operations.append({"kind": "sum"})

    def all_to_all_single(self, output, input, output_split_sizes=None, input_split_sizes=None):
        if self.is_proxy:
            raise SumTraceError("call run_proxy on the assistant")
        self._route(output, input, output_split_sizes, input_split_sizes)

    def _capture_matrix(self, sends, recvs):
        frame = torch.tensor(sends + recvs, dtype=torch.int32, device=self.device)
        gathered = [torch.empty_like(frame) for _ in range(self.logical_world_size)]
        dist.all_gather(gathered, frame)
        counts = [row.cpu().tolist() for row in gathered]
        size = self.logical_world_size
        matrix = [row[:size] for row in counts]
        if any(matrix[s][d] != counts[d][size + s] for s in range(size) for d in range(size)):
            raise SumTraceError("all-to-all sender and receiver counts disagree")
        return matrix

    def _route(self, output, input, output_splits, input_splits):
        self._begin_operation("all_to_all_single")
        tail = self.shapes[self.step] if self.replaying else None
        sends = recvs = None
        error = None
        try:
            if not self.is_proxy:
                sends, recvs = route_splits(output, input, output_splits, input_splits,
                                            self.logical_world_size, self.device)
                if max(sends + recvs) >= 2**31:
                    raise ValueError("row count exceeds supported int32 range")
                if self.replaying and tuple(input.shape[1:]) != tail:
                    raise SumTraceError(f"row shape changed at all-to-all {self.step}")
                tail = tuple(input.shape[1:])
        except Exception as exc:
            error = exc
        self._agree(_Phase.REDUCE, tail, error)

        matrix = self.operations[self.step]["send_rows"] if self.replaying else self._capture_matrix(sends, recvs)
        missing_results = {}
        exchange = expected = None

        def load_input(rank):
            row = matrix[rank]
            column = [peer[rank] for peer in matrix]
            with ZipFile(_archive_path(self.directory, rank)) as archive:
                saved = _read_tensor(archive, self.step, "input", (sum(row), *tail))
                missing_results[rank] = _read_tensor(archive, self.step, "result", (sum(column), *tail))
            return saved, row, column

        try:
            if self.replaying:
                if not self.is_proxy:
                    if sends != matrix[self.rank] or recvs != [row[self.rank] for row in matrix]:
                        raise SumTraceError(f"rank {self.rank} routing changed at all-to-all {self.step}")
                    self._compare(input, _read_tensor(self._archive, self.step, "input", tuple(input.shape)), "input")
                    expected = _read_tensor(self._archive, self.step, "result", tuple(output.shape))
                exchange = prepare_compressed_all_to_all(
                    output, input, sends, recvs, logical_world=self.logical_world_size,
                    load_input=load_input, device=self.device,
                )
            else:
                self._archive.writestr(_member(self.step, "input"), _encode(input))
        except Exception as exc:
            error = exc
        self._agree(_Phase.READY, error=error)

        def check_received(source, destination, chunk):
            nonlocal error
            try:
                start = sum(matrix[s][destination] for s in range(source))
                reference = missing_results[destination].narrow(0, start, matrix[source][destination])
                self._compare(chunk, reference, f"route {source}->{destination}")
            except Exception as exc:
                error = exc

        try:
            if self.replaying:
                exchange.exchange(verify_proxy_chunk=check_received)
                if not self.is_proxy:
                    self._compare(output, expected, "output")
            else:
                dist.all_to_all_single(output, input, output_split_sizes=recvs, input_split_sizes=sends)
                self._archive.writestr(_member(self.step, "result"), _encode(output))
        except Exception as exc:
            error = exc
        self._agree(_Phase.VERIFIED, error=error)
        if not self.replaying:
            self.operations.append({"kind": "all_to_all_single", "send_rows": matrix})
            self.shapes.append(tail)
        self.step += 1

    def run_proxy(self):
        if not self._active or self._failed or not self.is_proxy or self.step:
            raise SumTraceError("run_proxy requires a new replay assistant session")
        for operation in self.operations:
            if operation["kind"] == "sum":
                self._sum(None)
            else:
                self._route(None, None, None, None)

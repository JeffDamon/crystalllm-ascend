"""Opt-in capture and compressed replay of synchronous default-group FP32 SUMs.

Every group member must enter the context, perform the same ordered calls, and
leave the context before destroying the group. Keep default-group communication
inside the context limited to this API. Tensors are updated in place. Captured
archives contain operands and results, which may include model data.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from contextlib import ExitStack
from enum import IntEnum, auto
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import torch
import torch.distributed as dist

from .workload_trace import write_json


FORMAT = "crystalllm-ascend/sum-trace-v1"
MANIFEST = "sum_trace.json"


class SumTraceError(RuntimeError):
    """A SUM trace is incompatible, incomplete, or failed verification."""


class _Phase(IntEnum):
    FAILED = 0
    OPEN = auto()
    READY = auto()
    REDUCE = auto()
    VERIFIED = auto()
    FINISH = auto()
    PUBLISHED = auto()


def _digest_words(identity) -> tuple[int, ...]:
    key = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return struct.unpack("<8i", hashlib.sha256(key.encode()).digest())


def _archive_path(directory: Path, rank: int) -> Path:
    return directory / f"rank_{rank}.zip"


def _member(step: int, name: str) -> str:
    return f"{step}/{name}.f32"


def _encode(tensor: torch.Tensor) -> bytes:
    # The wire format is little-endian FP32 and does not deserialize Python objects.
    return tensor.detach().cpu().numpy().astype("<f4", copy=False).tobytes()


def _read_tensor(archive: ZipFile, step: int, kind: str, shape: tuple[int, ...]) -> torch.Tensor:
    member = _member(step, kind)
    try:
        record = archive.getinfo(member)
        if record.file_size != math.prod(shape) * 4 or record.compress_type != ZIP_STORED:
            raise SumTraceError(f"invalid payload size or encoding for SUM {step} {kind}")
        payload = archive.read(record)
    except (KeyError, OSError, BadZipFile) as exc:
        raise SumTraceError(f"missing or corrupt payload for SUM {step} {kind}") from exc
    if not payload:
        return torch.empty(shape, dtype=torch.float32)
    return torch.frombuffer(bytearray(payload), dtype=torch.float32).reshape(shape)


def _device(device) -> torch.device:
    backend = dist.get_backend()
    if backend == "gloo":
        expected = torch.device("cpu")
    elif backend == "hccl":
        expected = torch.device("npu", torch.npu.current_device())
    else:
        raise SumTraceError("the default group must use Gloo for CPU or HCCL for NPU")
    selected = expected if device is None else torch.device(device)
    if selected.type != expected.type or (
        expected.type == "npu" and selected.index is not None and selected != expected
    ):
        raise SumTraceError(f"SUM trace device must be the current {expected} device")
    return expected


class SumTrace:
    """Record or replay explicit calls to synchronous FP32 SUM.

    Sandbox physical ranks retain their logical rank numbers. The last
    physical rank supplies the sum of all remaining archived operands.
    Comparisons use the requested rtol and atol for FP32 reassociation.
    """

    format = FORMAT
    manifest_name = MANIFEST

    @classmethod
    def capture(cls, path: str | Path, *, device=None) -> SumTrace:
        """Create a capture in a new shared directory on every logical rank."""
        return cls(path, device=device, replay=False)

    @classmethod
    def replay(cls, path: str | Path, *, device=None, rtol: float = 1e-5, atol: float = 1e-6) -> SumTrace:
        """Replay on fewer physical ranks, with the last rank as the proxy."""
        return cls(path, device=device, replay=True, rtol=rtol, atol=atol)

    def __init__(self, path, *, device, replay: bool, rtol: float = 1e-5, atol: float = 1e-6):
        if not dist.is_initialized():
            raise SumTraceError("initialize the default process group before creating a SUM trace")
        self.directory = Path(path)
        self.device = _device(device)
        self.rank = dist.get_rank()
        self.physical_world_size = dist.get_world_size()
        self.logical_world_size = self.physical_world_size
        self.replaying = replay
        self.rtol = rtol
        self.atol = atol
        self.is_proxy = replay and self.rank == self.physical_world_size - 1
        self.step = 0
        self.shapes: list[tuple[int, ...]] = []
        self._active = False
        self._opened = False
        self._failed = False
        self._files = ExitStack()

    def _agree(self, phase: _Phase, identity=None, error: BaseException | None = None) -> None:
        # Exchange fixed-shape control data before variable-size collectives.
        try:
            digest = _digest_words(identity) if error is None else (0,) * 8
        except (TypeError, ValueError, RecursionError) as exc:
            error = exc
            digest = (0,) * 8
        local = [phase if error is None else _Phase.FAILED, self.step, *digest]
        try:
            frame = torch.tensor(local, dtype=torch.int32, device=self.device)
            frames = [torch.empty_like(frame) for _ in range(self.physical_world_size)]
            dist.all_gather(frames, frame)
            messages = [item.cpu().tolist() for item in frames]
            failed = [rank for rank, message in enumerate(messages) if message[0] == _Phase.FAILED]
            if error is not None:
                raise error
            if failed:
                raise SumTraceError(f"SUM {self.step} {phase.name.lower()} rejected by physical ranks {failed}")
            if any(message != local for message in messages):
                raise SumTraceError(f"SUM {self.step}: rank call count, phase, or tensor shape differs")
        except BaseException:
            self._failed = True
            raise

    def _read_manifest(self) -> dict:
        try:
            with (self.directory / self.manifest_name).open(encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, ValueError) as exc:
            raise SumTraceError("no readable completed SUM capture") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != self.format:
            raise SumTraceError("unsupported SUM capture format")
        identity = manifest.get("capture_id")
        if not isinstance(identity, str) or len(identity) != 32 or any(c not in "0123456789abcdef" for c in identity):
            raise SumTraceError("invalid SUM capture ID")
        if manifest.get("device_type") != self.device.type or manifest.get("dtype") != "float32":
            raise SumTraceError("capture and replay must use the same device type and FP32 dtype")
        logical = manifest.get("logical_world_size")
        if type(logical) is not int or not 2 <= self.physical_world_size < logical:
            raise SumTraceError("replay needs at least two physical ranks and fewer than captured ranks")
        steps = manifest.get("shapes")
        if not isinstance(steps, list) or not steps or any(
            not isinstance(shape, list) or not all(type(size) is int and size > 0 for size in shape)
            for shape in steps
        ):
            raise SumTraceError("capture contains missing or invalid tensor shapes")
        self.logical_world_size = logical
        self.shapes = [tuple(shape) for shape in steps]
        return manifest

    def __enter__(self) -> SumTrace:
        if self._opened:
            raise SumTraceError("a SUM trace session can only be opened once")
        self._opened = True
        manifest = None
        error = None
        try:
            if sys.byteorder != "little":
                raise SumTraceError("SUM trace requires a little-endian host")
            if self.replaying:
                if not all(math.isfinite(value) and value >= 0 for value in (self.rtol, self.atol)):
                    raise SumTraceError("rtol and atol must be finite and nonnegative")
                manifest = self._read_manifest()
            elif self.physical_world_size < 3:
                raise SumTraceError("capture needs at least three logical ranks")
            elif self.rank == 0:
                self.directory.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            error = exc
        identity = ["replay", manifest, self.rtol, self.atol] if manifest is not None else ["capture"]
        self._agree(_Phase.OPEN, identity, error)
        try:
            try:
                if not self.replaying:
                    self._archive = self._files.enter_context(
                        ZipFile(_archive_path(self.directory, self.rank), "x", compression=ZIP_STORED)
                    )
                elif not self.is_proxy:
                    self._archive = self._files.enter_context(ZipFile(_archive_path(self.directory, self.rank)))
                else:
                    absent = [
                        rank for rank in range(self.rank, self.logical_world_size)
                        if not _archive_path(self.directory, rank).is_file()
                    ]
                    if absent:
                        raise SumTraceError(f"missing SUM operand archives for logical ranks {absent}")
            except (OSError, BadZipFile, SumTraceError) as exc:
                error = exc
            self._agree(_Phase.READY, error=error)
        except BaseException:
            self._files.close()
            raise
        self._active = True
        return self

    def _input(self, tensor: torch.Tensor) -> torch.Tensor:
        if not isinstance(tensor, torch.Tensor) or (
            tensor.dtype != torch.float32
            or tensor.device != self.device
            or tensor.layout != torch.strided
            or tensor.numel() == 0
        ):
            raise SumTraceError("SUM requires a nonempty strided FP32 tensor on the session device")
        return tensor.detach().contiguous()

    def _compare(self, actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
        try:
            torch.testing.assert_close(actual.detach().cpu(), expected, rtol=self.rtol, atol=self.atol)
        except AssertionError as exc:
            raise SumTraceError(f"rank {self.rank} SUM {self.step} {name} mismatch: {exc}") from exc

    def _proxy_input(self, shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        with ZipFile(_archive_path(self.directory, self.rank)) as archive:
            merged = _read_tensor(archive, self.step, "input", shape)
            expected = _read_tensor(archive, self.step, "result", shape)
        for rank in range(self.rank + 1, self.logical_world_size):
            with ZipFile(_archive_path(self.directory, rank)) as archive:
                merged.add_(_read_tensor(archive, self.step, "input", shape))
        return merged.to(self.device), expected

    def _all_reduce(self, tensor: torch.Tensor | None) -> None:
        shape = None
        error = None
        expected = None
        try:
            if self.replaying and self.step >= len(self.shapes):
                raise SumTraceError(f"unexpected SUM {self.step}: capture is exhausted")
            if self.is_proxy:
                shape = self.shapes[self.step]
                work, expected = self._proxy_input(shape)
            else:
                work = self._input(tensor)
                shape = tuple(work.shape)
                if self.replaying:
                    if shape != self.shapes[self.step]:
                        raise SumTraceError(
                            f"rank {self.rank} SUM {self.step} shape {shape} differs from capture {self.shapes[self.step]}"
                        )
                    self._compare(work, _read_tensor(self._archive, self.step, "input", shape), "operand")
                    expected = _read_tensor(self._archive, self.step, "result", shape)
                else:
                    self._archive.writestr(_member(self.step, "input"), _encode(work))
        except Exception as exc:
            error = exc
        self._agree(_Phase.REDUCE, shape, error)
        try:
            dist.all_reduce(work, op=dist.ReduceOp.SUM)
        except BaseException:
            self._failed = True
            raise
        try:
            if self.replaying:
                self._compare(work, expected, "result")
            else:
                self._archive.writestr(_member(self.step, "result"), _encode(work))
            if tensor is not None and not tensor.is_contiguous():
                with torch.no_grad():
                    tensor.copy_(work)
        except Exception as exc:
            error = exc
        self._agree(_Phase.VERIFIED, error=error)
        if not self.replaying:
            self.shapes.append(shape)
        self.step += 1

    def all_reduce(self, tensor: torch.Tensor) -> None:
        """Apply a synchronous in-place SUM on the participating sandbox rank."""
        if not self._active or self._failed or self.is_proxy:
            raise SumTraceError("all_reduce requires an active capture or replay sandbox session")
        self._all_reduce(tensor)

    def run_proxy(self) -> None:
        """Replay the recorded call sequence on the last physical rank."""
        if not self._active or self._failed or not self.is_proxy or self.step:
            raise SumTraceError("run_proxy requires a newly opened replay proxy session")
        for _ in self.shapes:
            self._all_reduce(None)

    def _manifest(self):
        return {
            "format": self.format, "capture_id": uuid4().hex,
            "logical_world_size": self.logical_world_size, "device_type": self.device.type,
            "dtype": "float32", "shapes": self.shapes,
        }

    def __exit__(self, exc_type, error, traceback) -> None:
        self._active = False
        try:
            if self._failed:
                if error is None:
                    raise SumTraceError("SUM trace was aborted by an earlier failure")
                return
            if error is None and (not self.step or self.replaying and self.step != len(self.shapes)):
                error = SumTraceError(f"SUM call count differs: completed {self.step} calls")
            try:
                self._files.close()
            except Exception as exc:
                if error is None:
                    error = exc
            self._agree(_Phase.FINISH, error=error)
            if not self.replaying:
                try:
                    if self.rank == 0:
                        if not all(
                            _archive_path(self.directory, rank).is_file()
                            for rank in range(self.logical_world_size)
                        ):
                            raise SumTraceError("missing rank archives; use a shared directory for capture")
                        write_json(self.directory / self.manifest_name, self._manifest())
                except Exception as exc:
                    error = exc
                self._agree(_Phase.PUBLISHED, error=error)
        finally:
            self._files.close()

"""Check device dispatch even when only CPU PyTorch is available."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def timer_type(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "crystalllm" / "src"))
    from crystalllm.timer import CrystalTimers

    monkeypatch.setattr(CrystalTimers, "_instance", None)
    monkeypatch.setattr(CrystalTimers, "_initialized", False)
    monkeypatch.setattr(CrystalTimers, "_timers", {})
    return CrystalTimers


def test_host_only_without_accelerator(timer_type, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    cuda_sync = Mock(side_effect=AssertionError("host-only timing synchronized CUDA"))
    monkeypatch.setattr(torch.cuda, "synchronize", cuda_sync)
    timers = timer_type(record_host_time=True, record_device_time=False, device_type="npu")
    timer = timers("host").start()
    timer.stop()
    timers.stop()
    host_ns, device_ns = timers.gather_result()[0][timer][0]
    assert host_ns >= 0
    assert device_ns == -1


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_event_selection_and_ms_to_ns(timer_type, monkeypatch, device_type):
    backend = Mock()
    start, end = Mock(), Mock()
    start.elapsed_time.return_value = 1.25
    backend.Event.side_effect = [start, end]
    if device_type == "cuda":
        monkeypatch.setattr(torch, "cuda", backend)
        timers = timer_type()  # Existing callers default to CUDA.
    else:
        monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=backend))
        timers = timer_type(device_type=device_type)
    timer = timers("device").start()
    timer.stop()
    timers.stop()
    assert timers.gather_result()[0][timer] == [[-1, 1_250_000]]
    start.record.assert_called_once_with()
    end.record.assert_called_once_with()
    backend.synchronize.assert_called_once_with()

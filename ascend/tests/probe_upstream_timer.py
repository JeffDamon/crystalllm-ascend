"""Measure and validate an accelerator matmul using the original CrystalTimers API."""

import argparse
import json

import torch

from crystalllm.timer import CrystalTimers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0", help="One visible accelerator, e.g. npu:0 or cuda:0")
    options = parser.parse_args()
    if options.device.split(":")[0] == "npu":
        import torch_npu  # noqa: F401 -- register the device with PyTorch

    device = torch.device(options.device)
    if device.type not in ("npu", "cuda"):
        parser.error("the hardware probe requires an NPU or CUDA device")
    accelerator = getattr(torch, device.type)
    accelerator.set_device(device)
    size = 512
    inputs = torch.ones((size, size), device=device, dtype=torch.float32)
    torch.mm(inputs, inputs)
    accelerator.synchronize()

    timers = CrystalTimers(device_type=device.type, record_host_time=True)
    timer = timers("matmul").start()
    product = torch.mm(inputs, inputs)
    timer.stop()
    timers.stop()
    host_ns, device_ns = timers.gather_result()[0][timer][0]
    if host_ns <= 0 or device_ns <= 0:
        raise RuntimeError(f"Expected positive host and accelerator timing, got {host_ns}, {device_ns} ns")
    torch.testing.assert_close(product.cpu(), torch.full((size, size), float(size)), rtol=0, atol=0)
    print(json.dumps({"device": str(device), "shape": [size, size], "host_ns": host_ns, "device_ns": device_ns}))


if __name__ == "__main__":
    main()

"""Check the local Ascend environment for the CrystalLLM prototype."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import importlib
import io
import json
import os
import platform
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


VERSION_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)+)[0-9a-zA-Z.+_-]*")
INSTALL_VERSION = re.compile(r"(?im)^\s*version\s*=\s*[\"']?([0-9][0-9a-zA-Z.+_-]*)")
SAFE_DEVICE_NAME = re.compile(r"[a-zA-Z0-9 _.-]{1,80}")
RANK_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")
NETWORK_ENV = (
    "MASTER_ADDR",
    "MASTER_PORT",
    "HCCL_SOCKET_IFNAME",
    "HCCL_SOCKET_FAMILY",
    "HCCL_IF_IP",
    "HCCL_CONNECT_TIMEOUT",
    "HCCL_EXEC_TIMEOUT",
    "HCCL_ALGO",
    "GLOO_SOCKET_IFNAME",
    "RANK_TABLE_FILE",
)


def _version(value: Any) -> str | None:
    if isinstance(value, str):
        value = value.strip()
        if VERSION_PATTERN.fullmatch(value):
            return value
    return None


def _installer_version(file: Path) -> str | None:
    try:
        with file.open(encoding="utf-8", errors="replace") as handle:
            match = INSTALL_VERSION.search(handle.read(16_384))
    except (OSError, ValueError):
        return None
    return _version(match.group(1)) if match else None


def _toolkit_version(env: Mapping[str, str]) -> str | None:
    architecture = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    configured = (
        Path(env[key])
        for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME")
        if env.get(key)
    )
    candidates = (
        *configured, Path("/usr/local/Ascend/cann"), Path("/usr/local/Ascend/ascend-toolkit/latest"),
    )
    for root in candidates:
        for prefix in (root, root / f"{architecture}-linux", root / "latest" / f"{architecture}-linux"):
            version = _installer_version(prefix / "ascend_toolkit_install.info")
            if version:
                return version
    return None


def _parsed_int(text: str | None, minimum: int, maximum: int = 2**31 - 1) -> int | None:
    if text is not None and len(text) <= 10 and re.fullmatch(r"[0-9]+", text):
        value = int(text)
        if minimum <= value <= maximum:
            return value
    return None


def _versions(torch: Any, torch_npu: Any, env: Mapping[str, str]) -> dict[str, str | None]:
    versions = {
        "python": platform.python_version(),
        "torch": _version(getattr(torch, "__version__", None)),
        "torch_npu": _version(getattr(torch_npu, "__version__", None)),
        "cann": None,
        "cann_source": None,
        "hccl": None,
        "driver": None,
    }
    if torch_npu is not None:
        try:
            get_version = importlib.import_module("torch_npu.utils").get_cann_version
        except (AttributeError, ImportError, OSError, RuntimeError):
            get_version = None
        if get_version:
            for key in ("cann", "hccl", "driver"):
                try:
                    versions[key] = _version(get_version(module=key.upper()))
                except Exception:
                    # Some installed extension builds omit individual version probes.
                    continue
            if versions["cann"]:
                versions["cann_source"] = "torch_npu.utils"
    if versions["cann"] is None:
        versions["cann"] = _toolkit_version(env)
        if versions["cann"]:
            versions["cann_source"] = "ascend_toolkit_install.info"
    return versions


def _rank_configuration(env: Mapping[str, str], devices: int) -> tuple[dict[str, int | None], list[str]]:
    values = {key: _parsed_int(env.get(key), 1 if key.endswith("WORLD_SIZE") else 0) for key in RANK_ENV}
    failures = [f"{key} is set to an invalid integer" for key in RANK_ENV if key in env and values[key] is None]
    for name, size_name in (("RANK", "WORLD_SIZE"), ("LOCAL_RANK", "LOCAL_WORLD_SIZE")):
        rank, size = values[name], values[size_name]
        if rank is not None and size is not None and rank >= size:
            failures.append(f"{name} must be lower than {size_name}")
    local_size, global_size, local_rank = values["LOCAL_WORLD_SIZE"], values["WORLD_SIZE"], values["LOCAL_RANK"]
    if local_size is not None and global_size is not None and local_size > global_size:
        failures.append("LOCAL_WORLD_SIZE must not exceed WORLD_SIZE")
    if local_size is not None and local_size > devices:
        failures.append("LOCAL_WORLD_SIZE exceeds the count of visible NPUs")
    if local_rank is not None and local_rank >= devices:
        failures.append("LOCAL_RANK is outside the visible NPU range")
    return values, failures


def _network_settings(env: Mapping[str, str]) -> dict[str, Any]:
    settings: dict[str, Any] = {"configured": {key: bool(env.get(key)) for key in NETWORK_ENV}}
    if env.get("MASTER_PORT"):
        settings["master_port_valid"] = _parsed_int(env["MASTER_PORT"], 1, 65535) is not None
    return settings


def _load_hccl() -> bool:
    try:
        library = ctypes.CDLL("libhccl.so")
        for symbol in ("HcclGetRootInfo", "HcclCommInitRootInfo", "HcclAllReduce"):
            getattr(library, symbol)
    except (AttributeError, OSError):
        return False
    return True


def _probe_npu(torch: Any, minimum: int, required_name: str | None) -> dict[str, Any]:
    report = {
        "visible_count": 0,
        "minimum_count": minimum,
        "available": False,
        "device_names": [],
        "matches_required_name": None,
        "probe_failed": False,
    }
    npu = getattr(torch, "npu", None)
    if npu is None:
        return report
    try:
        report["available"] = bool(npu.is_available())
        report["visible_count"] = npu.device_count()
        raw_names = [npu.get_device_name(index) for index in range(report["visible_count"])]
    except Exception:
        report["probe_failed"] = True
        return report
    report["device_names"] = sorted({name for name in raw_names if isinstance(name, str) and SAFE_DEVICE_NAME.fullmatch(name)})
    if required_name:
        report["matches_required_name"] = bool(raw_names) and all(
            isinstance(name, str) and required_name.lower() in name.lower()
            for name in raw_names
        )
    return report


def _import_module(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except Exception:
        # Import failures may include installation paths or hostnames.
        return None


def inspect_runtime(
    expected_cann: str = "9.2",
    min_devices: int = 1,
    check_network_env: bool = False,
    required_device_name: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Check imports, local device discovery and HCCL loading without a rendezvous."""
    env = os.environ if env is None else env
    failures = []
    system = platform.system()
    if system != "Linux":
        failures.append("The Ascend runtime is expected on Linux")
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        torch = _import_module("torch")
        torch_npu = _import_module("torch_npu") if torch is not None else None
        versions = _versions(torch, torch_npu, env)
        npu = _probe_npu(torch, min_devices, required_device_name)
        try:
            backend_available = bool(
                torch is not None and torch.distributed.is_backend_available("hccl")
            )
        except (AttributeError, RuntimeError):
            backend_available = False
        hccl_library = _load_hccl()

    if torch is None:
        failures.append("PyTorch could not be imported")
    if torch_npu is None:
        failures.append("TorchNPU could not be imported")
    cann = versions["cann"]
    version_match = VERSION_PATTERN.fullmatch(cann) if cann is not None else None
    actual = version_match.group(1).split(".") if version_match else []
    expected = expected_cann.split(".")
    if actual[:len(expected)] != expected:
        failures.append(f"Could not verify CANN {expected_cann} in the active environment")
    if not npu["available"] or npu["visible_count"] < min_devices or npu["probe_failed"]:
        failures.append(f"Could not verify at least {min_devices} visible NPUs")
    if npu["matches_required_name"] is False:
        failures.append("The visible NPU names did not match --device-name-contains")
    if not backend_available:
        failures.append("The PyTorch HCCL distributed backend is unavailable")
    if not hccl_library:
        failures.append("libhccl.so or its required symbols could not be loaded")

    ranks, rank_failures = _rank_configuration(env, npu["visible_count"])
    failures.extend(rank_failures)
    report = {
        "status": "fail" if failures else "pass",
        "system": system,
        "machine": platform.machine(),
        "expected_cann": expected_cann,
        "versions": versions,
        "npu": npu,
        "ranks": ranks,
        "hccl": {"pytorch_backend": backend_available, "library_and_symbols": hccl_library},
        "failures": failures,
    }
    if check_network_env:
        report["network"] = _network_settings(env)
        if report["network"].get("master_port_valid") is False:
            failures.append("MASTER_PORT does not contain a valid TCP port")
            report["status"] = "fail"
    return report


def _cann_argument(value: str) -> str:
    if not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", value):
        raise argparse.ArgumentTypeError("expected a major.minor or major.minor.patch version")
    return value


def _device_count_argument(value: str) -> int:
    number = _parsed_int(value, 1)
    if number is None:
        raise argparse.ArgumentTypeError("expected a positive device count")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-cann", default="9.2", type=_cann_argument)
    parser.add_argument("--min-devices", default=1, type=_device_count_argument)
    parser.add_argument("--device-name-contains", help="check a substring of every visible device name")
    parser.add_argument("--check-network-env", action="store_true", help="report whether known networking variables are configured")
    parser.add_argument("--output", type=Path, help="write the JSON diagnostics to this file")
    args = parser.parse_args(argv)
    report = inspect_runtime(args.expected_cann, args.min_devices, args.check_network_env, args.device_name_contains)
    output = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        try:
            args.output.write_text(output, encoding="utf-8")
        except OSError:
            parser.exit(2, "preflight could not write the output file\n")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

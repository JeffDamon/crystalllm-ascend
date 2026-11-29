import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from crystal_ascend import preflight


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(
            __version__="2.10.0",
            npu=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 2,
                get_device_name=lambda index: "Ascend950DT",
            ),
            distributed=SimpleNamespace(is_backend_available=lambda backend: backend == "hccl"),
        )
        self.torch_npu = SimpleNamespace(__version__="2.10.0.post7")
        versions = {"CANN": "9.2.0", "HCCL": "9.2.0", "DRIVER": "26.2.0"}
        self.modules = {
            "torch": self.torch,
            "torch_npu": self.torch_npu,
            "torch_npu.utils": SimpleNamespace(get_cann_version=lambda module: versions[module]),
        }

        def load(name):
            if name not in self.modules:
                raise ImportError("secret hostname in native library exception")
            return self.modules[name]

        self.start_patch(patch.object(preflight.importlib, "import_module", side_effect=load))
        self.start_patch(patch.object(preflight.platform, "system", return_value="Linux"))
        self.hccl = self.start_patch(patch.object(preflight, "_load_hccl", return_value=True))
        self.start_patch(patch.object(preflight.platform, "machine", return_value="aarch64"))

    def start_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_versions_device_and_hccl_are_reported(self):
        result = preflight.inspect_runtime(
            min_devices=2,
            required_device_name="950dt",
            env={"RANK": "3", "WORLD_SIZE": "4", "LOCAL_RANK": "1", "LOCAL_WORLD_SIZE": "2"},
        )
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["npu"]["device_names"], ["Ascend950DT"])
        self.assertEqual(result["versions"]["cann"], "9.2.0")
        self.assertEqual(result["versions"]["driver"], "26.2.0")
        self.assertEqual(result["ranks"]["WORLD_SIZE"], 4)

    def test_network_values_and_malformed_env_are_redacted(self):
        result = preflight.inspect_runtime(
            check_network_env=True,
            env={
                "MASTER_ADDR": "secret-host.example",
                "HCCL_IF_IP": "192.0.2.99",
                "MASTER_PORT": "123456",
                "RANK": "bad-secret-rank",
                "RANK_TABLE_FILE": r"C:\secret\rank-table.json",
            },
        )
        self.assertEqual(result["status"], "fail")
        self.assertTrue(result["network"]["configured"]["MASTER_ADDR"])
        self.assertTrue(result["network"]["configured"]["HCCL_IF_IP"])
        self.assertFalse(result["network"]["master_port_valid"])
        output = json.dumps(result)
        for value in ("secret-host", "192.0.2.99", "123456", "bad-secret-rank", "rank-table.json"):
            self.assertNotIn(value, output)

    def test_missing_driver_components_cannot_pass(self):
        self.hccl.return_value = False
        self.torch.distributed.is_backend_available = lambda backend: False
        result = preflight.inspect_runtime(min_devices=3, expected_cann="9.20", env={})
        self.assertEqual(result["status"], "fail")
        self.assertFalse(result["hccl"]["library_and_symbols"])
        self.assertFalse(result["hccl"]["pytorch_backend"])
        self.assertIn("Could not verify CANN 9.20 in the active environment", result["failures"])
        self.assertIn("Could not verify at least 3 visible NPUs", result["failures"])

    def test_toolkit_install_metadata_fallback(self):
        self.modules.pop("torch_npu.utils")
        with tempfile.TemporaryDirectory() as temporary:
            toolkit = Path(temporary)
            arch = toolkit / "aarch64-linux"
            arch.mkdir()
            (arch / "ascend_toolkit_install.info").write_text("path=/secret/host\nversion=9.2.1\n", encoding="utf-8")
            result = preflight.inspect_runtime(env={"ASCEND_HOME_PATH": str(toolkit)})
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["versions"]["cann"], "9.2.1")
        self.assertEqual(result["versions"]["cann_source"], "ascend_toolkit_install.info")
        self.assertNotIn("secret", json.dumps(result))

    def test_local_world_size_cannot_exceed_visible_devices(self):
        result = preflight.inspect_runtime(env={"WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "3", "LOCAL_RANK": "2"})
        self.assertEqual(result["status"], "fail")
        self.assertIn("LOCAL_WORLD_SIZE exceeds the count of visible NPUs", result["failures"])
        self.assertIn("LOCAL_RANK is outside the visible NPU range", result["failures"])

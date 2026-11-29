import hashlib

import pytest

from crystal_ascend.workload_trace import (
    CaptureReader, CaptureWriter, MANIFEST, load_manifest, load_sandbox_checksums,
    publish_manifest, write_sandbox_checksums,
)


RUN_ID = "c" * 32


def test_capture_round_trip_and_exact_configuration(tmp_path):
    config = {"steps": 1, "microbatches": 2, "dtype": "bfloat16"}
    with CaptureWriter(tmp_path, RUN_ID, 1, config) as writer:
        writer.write(0, 0, b"first", b"12", 3)
        writer.write(0, 1, b"second", b"34", 5)
    write_sandbox_checksums(tmp_path, RUN_ID, 0, ["0" * 64])
    publish_manifest(tmp_path, RUN_ID, 2, config)
    assert load_manifest(tmp_path, 2, config) == RUN_ID
    assert load_sandbox_checksums(tmp_path, RUN_ID, 0, 1) == ["0" * 64]
    with CaptureReader(tmp_path, RUN_ID, 1, config, 2) as reader:
        assert reader.read(0, 1) == (hashlib.sha256(b"second").hexdigest(), 5, b"34")
    with CaptureReader(tmp_path, RUN_ID, 1, config, 3) as reader:
        with pytest.raises(ValueError, match="payload size"):
            reader.read(0, 1)
    with pytest.raises(ValueError, match="settings differ"):
        load_manifest(tmp_path, 2, config | {"dtype": "float32"})
    with pytest.raises(ValueError, match="world size or rank layout"):
        load_manifest(tmp_path, 4, config)


def test_partial_capture_is_not_published(tmp_path):
    config = {"steps": 2, "microbatches": 1}
    with pytest.raises(ValueError, match="before all gradient records"):
        with CaptureWriter(tmp_path, RUN_ID, 1, config) as writer:
            writer.write(0, 0, b"input", b"grad", 3)
    assert list((tmp_path / RUN_ID).iterdir()) == []
    with pytest.raises(ValueError, match="missing the archive"):
        publish_manifest(tmp_path, RUN_ID, 2, config)
    assert not (tmp_path / MANIFEST).exists()

"""Versioned binary gradient records for the synthetic PP2 trainer."""

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_STORED, ZipFile


TRACE_VERSION = 2
MANIFEST = "capture.json"


def write_json(path, value):
    """Publish one JSON file atomically, including on a shared filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _trace_path(trace_dir, run_id, rank):
    return Path(trace_dir) / run_id / f"rank_{rank}.zip"


def _sandbox_path(trace_dir, run_id, rank):
    return Path(trace_dir) / run_id / f"sandbox_{rank}.json"


def _is_hex(value, digits):
    return isinstance(value, str) and len(value) == digits and all(c in "0123456789abcdef" for c in value)


def _key(step, microbatch):
    return f"step_{step}/microbatch_{microbatch}"


class CaptureWriter:
    def __init__(self, trace_dir, run_id, rank, config):
        self.path = _trace_path(trace_dir, run_id, rank)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = self.path.with_suffix(".tmp")
        self.config = config
        self.metadata = {"rank": rank, "run_id": run_id, "records": {}}

    def __enter__(self):
        self.archive = ZipFile(self.temporary, mode="x", compression=ZIP_STORED)
        return self

    def write(self, step, microbatch, activation, gradient, duration_ns):
        key = _key(step, microbatch)
        if key in self.metadata["records"]:
            raise ValueError(f"duplicate capture record {key}")
        self.archive.writestr(f"{key}.bin", gradient)
        self.metadata["records"][key] = {
            "activation_sha256": hashlib.sha256(activation).hexdigest(),
            "compute_ns": duration_ns,
        }

    def __exit__(self, error_type, _error, _traceback):
        try:
            with self.archive:
                if error_type is None:
                    if len(self.metadata["records"]) != self.config["steps"] * self.config["microbatches"]:
                        raise ValueError("trace closed before all gradient records were written")
                    self.archive.writestr("records.json", json.dumps(self.metadata))
            if error_type is None:
                os.replace(self.temporary, self.path)
        finally:
            self.temporary.unlink(missing_ok=True)


def write_sandbox_checksums(trace_dir, run_id, rank, checksums):
    write_json(_sandbox_path(trace_dir, run_id, rank), {"rank": rank, "run_id": run_id, "steps": checksums})


def load_sandbox_checksums(trace_dir, run_id, rank, steps):
    path = _sandbox_path(trace_dir, run_id, rank)
    with path.open(encoding="utf-8") as stream:
        fingerprints = json.load(stream)
    if not isinstance(fingerprints, dict) or fingerprints.get("rank") != rank or fingerprints.get("run_id") != run_id:
        raise ValueError(f"invalid sandbox rank or run identification in {path}")
    checksums = fingerprints.get("steps")
    if not isinstance(checksums, list) or len(checksums) != steps or not all(_is_hex(value, 64) for value in checksums):
        raise ValueError(f"invalid sandbox checksums in {path}")
    return checksums


def publish_manifest(trace_dir, run_id, world_size, config):
    """Publish the completed set after all pipeline partners have written their traces."""
    ranks = list(range(1, world_size, 2))
    for rank in ranks:
        if not _trace_path(trace_dir, run_id, rank).is_file():
            raise ValueError(f"capture directory is missing the archive for rank {rank}; use a shared trace directory")
        load_sandbox_checksums(trace_dir, run_id, rank - 1, config["steps"])
    write_json(
        Path(trace_dir) / MANIFEST,
        {"version": TRACE_VERSION, "run_id": run_id, "world_size": world_size, "ranks": ranks, "config": config},
    )


def read_manifest(trace_dir):
    path = Path(trace_dir) / MANIFEST
    if not path.is_file():
        raise ValueError(f"no completed capture manifest at {path}")
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or manifest.get("version") != TRACE_VERSION:
        raise ValueError(f"unsupported trace version in {path}")
    run_id = manifest.get("run_id")
    if not _is_hex(run_id, 32):
        raise ValueError(f"invalid capture run ID in {path}")
    world_size = manifest.get("world_size")
    ranks = manifest.get("ranks")
    if type(world_size) is not int or world_size < 2 or world_size % 2 or not isinstance(ranks, list):
        raise ValueError(f"invalid capture world size or rank layout in {path}")
    if len(ranks) != world_size // 2 or any(rank != 2 * i + 1 for i, rank in enumerate(ranks)):
        raise ValueError(f"invalid capture world size or rank layout in {path}")
    if not isinstance(manifest.get("config"), dict):
        raise ValueError(f"invalid capture configuration in {path}")
    return manifest


def load_manifest(trace_dir, world_size, config):
    manifest = read_manifest(trace_dir)
    if manifest["world_size"] != world_size:
        raise ValueError(f"capture world size or rank layout differs from this replay in {trace_dir}")
    if manifest["config"] != config:
        raise ValueError(f"capture settings differ from replay settings in {trace_dir}")
    return manifest["run_id"]


class CaptureReader:
    def __init__(self, trace_dir, run_id, rank, config, payload_size):
        self.path = _trace_path(trace_dir, run_id, rank)
        self.run_id = run_id
        self.rank = rank
        self.config = config
        self.payload_size = payload_size

    def __enter__(self):
        self.archive = ZipFile(self.path, mode="r")
        try:
            info = json.loads(self.archive.read("records.json"))
            if not isinstance(info, dict) or info.get("rank") != self.rank or info.get("run_id") != self.run_id:
                raise ValueError(f"capture rank or run ID mismatch in {self.path}")
            self.records = info.get("records")
            if not isinstance(self.records, dict) or len(self.records) != self.config["steps"] * self.config["microbatches"]:
                raise ValueError(f"incorrect number of microbatch records in {self.path}")
        except BaseException:
            self.archive.close()
            raise
        return self

    def read(self, step, microbatch):
        key = _key(step, microbatch)
        record = self.records.get(key)
        if not isinstance(record, dict):
            raise ValueError(f"missing or invalid record {key} in {self.path}")
        duration_ns = record.get("compute_ns")
        activation_hash = record.get("activation_sha256")
        if type(duration_ns) is not int or duration_ns < 0:
            raise ValueError(f"invalid compute duration for {key} in {self.path}")
        if not _is_hex(activation_hash, 64):
            raise ValueError(f"invalid activation checksum for {key} in {self.path}")
        entry = self.archive.getinfo(f"{key}.bin")
        if entry.file_size != self.payload_size:
            raise ValueError(f"invalid gradient payload size for {key} in {self.path}")
        return activation_hash, duration_ns, self.archive.read(entry)

    def __exit__(self, _error_type, _error, _traceback):
        self.archive.close()

"""Export the blocking PP2 workload's rank-local spans to upstream CrystalGraph."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import sleep

from .report import read_run

# Editable installs can use the planner in this checkout without installing the
# upstream CUDA runtime. Wheel installs can supply crystalllm/src on PYTHONPATH.
_UPSTREAM_SRC = Path(__file__).resolve().parents[2] / "crystalllm" / "src"
if (_UPSTREAM_SRC / "crystalllm" / "planning" / "graph.py").is_file():
    sys.path.insert(0, str(_UPSTREAM_SRC))

from crystalllm.planning import (  # noqa: E402
    CrystalGCommPattern, CrystalGCommTasks, CrystalGDep, CrystalGraph,
    CrystalGSpan, CrystalGSpanId, CrystalGSpanPoint,
    DependencyType, SpanPointType, SpanType,
)


def _nanoseconds(milliseconds):
    if type(milliseconds) not in (int, float) or milliseconds < 0:
        raise ValueError(f"invalid elapsed time in milliseconds: {milliseconds!r}")
    ns = milliseconds * 1_000_000
    if isinstance(ns, float) and not math.isfinite(ns):
        raise ValueError(f"invalid elapsed time in milliseconds: {milliseconds!r}")
    return round(ns)


def _communication(rank, world_size, event, index):
    # In this workload each adjacent pair exchanges a forward activation then a
    # backward gradient for every microbatch, using the world process group.
    microbatch, backward = divmod(index, 2)
    direction = "backward" if backward else "forward"
    sending = (rank % 2) == backward
    peer = rank ^ 1
    observed = (event.get("peer"), event.get("direction"), event["name"], event.get("microbatch"))
    expected = (peer, direction, "send" if sending else "recv", microbatch)
    if type(event.get("peer")) is not int or observed != expected:
        raise ValueError(f"unexpected PP2 peer, direction, operation or microbatch at exchange {index}")
    # Match upstream _p2p_comm_tasks, including the two-rank ring where the
    # same peer is both downstream and upstream.
    if sending:
        to_downstream = peer == (rank + 1) % world_size
        pattern = CrystalGCommPattern.P2P_DN if to_downstream else CrystalGCommPattern.P2P_UP
    else:
        from_upstream = peer == (rank - 1) % world_size
        pattern = CrystalGCommPattern.P2P_UP if from_upstream else CrystalGCommPattern.P2P_DN
    return CrystalGCommTasks(f"0_{min(rank, peer)}:{max(rank, peer)}", [pattern], async_op=False)


def _rank_step(graph, rank, world_size, step, microbatches, next_comm):
    proc_durations = {}
    comm_durations = defaultdict(list)
    previous = None
    previous_end = 0
    comm_count = 0
    step_ns = _nanoseconds(step["elapsed_ms"])

    def append_span(description, duration, tasks=None):
        nonlocal previous, comm_count
        if tasks is None:
            span_id = CrystalGSpanId("_proc", len(proc_durations))
            proc_durations[str(span_id.count_field)] = duration
            span = CrystalGSpan(SpanType.PROC, span_id)
        else:
            span_id = CrystalGSpanId("_comm", next_comm + comm_count)
            comm_count += 1
            comm_durations[tasks.channel].append(duration)
            span = CrystalGSpan(SpanType.COMM, span_id, tasks)
        graph.add_span(rank, span)
        graph.add_span_desc(rank, span_id, description)
        if previous is not None:
            graph.add_dependency(CrystalGDep(
                DependencyType.UNIDIRECT,
                CrystalGSpanPoint(rank, previous, SpanPointType.STOP),
                CrystalGSpanPoint(rank, span_id, SpanPointType.START),
            ))
        previous = span_id

    spans = step.get("spans")
    if not isinstance(spans, list) or not spans:
        raise ValueError("no PP2 spans in this step")
    for event in spans:
        if not isinstance(event, dict) or not isinstance(event.get("name"), str) or not event["name"]:
            raise ValueError("invalid PP2 span or missing name")
        start = _nanoseconds(event.get("start_ms"))
        duration = _nanoseconds(event.get("duration_ms"))
        if start < previous_end or start + duration > step_ns:
            raise ValueError("span overlaps its predecessor or is outside the timed step")
        if start > previous_end:
            append_span("unattributed host interval", start - previous_end)
        kind = event.get("kind")
        name = event["name"]
        microbatch = event.get("microbatch")
        if microbatch is not None and (type(microbatch) is not int or not 0 <= microbatch < microbatches):
            raise ValueError("invalid microbatch in PP2 span")
        tasks = None
        if kind == "communication":
            tasks = _communication(rank, world_size, event, comm_count)
            name = f"{name} {event['direction']}"
        elif kind not in ("compute", "replay_delay"):
            raise ValueError(f"unknown PP2 span kind {kind!r}")
        description = f"{kind} {name}"
        if microbatch is not None:
            description += f" microbatch {microbatch}"
        append_span(description, duration, tasks)
        previous_end = start + duration
    if comm_count != 2 * microbatches:
        raise ValueError("step is missing PP2 exchanges")
    if previous_end < step_ns:
        append_span("unattributed host interval", step_ns - previous_end)
    return {"proc": proc_durations, "comm": dict(comm_durations)}, next_comm + comm_count


def _write_gzip_json(path, data):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False)


def export_graph(run_dir, output):
    """Validate a single complete run and publish a graph bundle in a new directory."""
    run_dir, output = Path(run_dir), Path(output)
    if output.exists():
        raise FileExistsError(f"choose a new graph output directory: {output}")
    with (run_dir / "rank_0.json").open(encoding="utf-8") as stream:
        rank_zero = json.load(stream)
    mode = rank_zero.get("mode") if isinstance(rank_zero, dict) else None
    if mode not in ("baseline", "capture", "replay"):
        raise ValueError("expected a PP2 baseline, capture, or replay directory")
    ranks = read_run(run_dir, mode)
    first = ranks[0]
    world = first["world_size"]
    if world < 2 or world % 2 or set(ranks) != set(range(world)) or first["sandbox_ranks"] != list(range(0, world, 2)):
        raise ValueError("expected a complete PP2 run with adjacent pipeline pairs and even sandbox ranks")
    config = first["config"]
    graphs = {rank: {} for rank in ranks}
    profiles = {rank: {} for rank in ranks}
    next_comm = {rank: 0 for rank in ranks}
    for step in range(config["steps"]):
        graph = CrystalGraph()
        # The blocking workload serializes the measured spans on each rank.
        # This required legacy field describes that schedule, not device capacity.
        graph.set_max_connections(1)
        for rank, result in ranks.items():
            try:
                profiles[rank][step], next_comm[rank] = _rank_step(
                    graph, rank, world, result["steps"][step], config["microbatches"], next_comm[rank],
                )
            except ValueError as error:
                raise ValueError(f"rank {rank} step {step}: {error}") from error
        for even in range(0, world, 2):
            graph.set_channel_members(f"0_{even}:{even + 1}", [even, even + 1])
        graph.set_sandbox_ranks(first["sandbox_ranks"])
        graph.analyze()  # Fail on peer matching or inconsistent dependencies before publishing.
        for rank in ranks:
            graphs[rank][step] = graph.to_rank_dict(rank)

    manifest = {
        "format": "crystalllm-ascend/pp2-graph-v1",
        "mode": mode, "run_id": first["run_id"], "world_size": world,
        "sandbox_ranks": first["sandbox_ranks"], "steps": config["steps"],
        "warmup_steps": config["warmup_steps"], "backend": config["backend"],
        "duration_source": "rank-local host elapsed ns, including blocking communication waits",
        "group_metadata": "world group header only",
    }
    group = dict(ranks=list(range(world)), backend=config["backend"], group_name="0", group_desc="world", timeout=None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pp2-graph-", dir=output.parent) as temporary:
        target = Path(temporary) / "bundle"
        for subdir in ("graph", "groups", "runtime_profiler"):
            (target / subdir).mkdir(parents=True)
        for rank in ranks:
            _write_gzip_json(target / "graph" / f"graph_{rank}.json.gz", graphs[rank])
            _write_gzip_json(target / "runtime_profiler" / f"runtime_profiler_{rank}.json.gz", profiles[rank])
            with gzip.open(target / "groups" / f"trace_{rank}.log.gz", "wt", encoding="utf-8") as stream:
                stream.write(f"NEW_GROUP#{group!r}\n")
        (target / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Windows scanners can briefly hold a newly closed file in the tree.
        # Retry only a transient sharing/access error on a still-unused target.
        for attempt in range(5):
            try:
                target.rename(output)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32) or output.exists() or attempt == 4:
                    raise
                sleep(0.05 * (2**attempt))
    return manifest


def load_bundle(directory):
    """Read an exported bundle through upstream's graph, profiler and group readers."""
    from crystalllm.replay.graph_bundle import CrystalGraphBundle

    directory = Path(directory)
    meta = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
    if meta["format"] != "crystalllm-ascend/pp2-graph-v1":
        raise ValueError("unsupported Ascend graph bundle format")
    return CrystalGraphBundle.load(
        graph_dir=str(directory / "graph"), trace_dir=str(directory / "groups"),
        profiler_dir=str(directory / "runtime_profiler"), sandbox_ranks=meta["sandbox_ranks"],
        # Load all adjacent pairs in one merge. Peer channels retain pair boundaries.
        pp_rank_stride=1, own_rank=0, world_size=meta["world_size"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="PP2 rank_*.json directory")
    parser.add_argument("--output", required=True, type=Path, help="New graph bundle directory")
    args = parser.parse_args(argv)
    try:
        meta = export_graph(args.run_dir, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Graph export failed: {error}\n")
    print(f"Exported {meta['steps']} steps over {meta['world_size']} ranks to {args.output}")


if __name__ == "__main__":
    main()

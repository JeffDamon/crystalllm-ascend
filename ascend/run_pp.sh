#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo 'Usage: bash ascend/run_pp.sh NEW_OUTPUT_DIRECTORY [workload options]' >&2
    exit 2
fi

out=$1
shift
workers=${NPROC_PER_NODE:-2}
device=${DEVICE:-npu}
if [[ ! $workers =~ ^[1-9][0-9]*$ ]] || (( workers < 2 || workers % 2 )); then
    echo 'NPROC_PER_NODE must be even and at least 2.' >&2
    exit 2
fi
if [[ $device != npu && $device != cpu ]]; then
    echo 'DEVICE must be npu or cpu.' >&2
    exit 2
fi

mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
launch=(python -m torch.distributed.run --standalone --nproc-per-node "$workers" --module crystal_ascend.workload)
common=(--device "$device" "$@")
"${launch[@]}" baseline --output-dir "$out/baseline" "${common[@]}"
"${launch[@]}" capture --output-dir "$out/capture" --trace-dir "$out/trace" "${common[@]}"
"${launch[@]}" replay --output-dir "$out/replay" --trace-dir "$out/trace" "${common[@]}"
python -m crystal_ascend.report "$out/baseline" "$out/replay" --output "$out/report.json"
python -m crystal_ascend.graph_export --run-dir "$out/baseline" --output "$out/graph-baseline"
echo "Report: $out/report.json"

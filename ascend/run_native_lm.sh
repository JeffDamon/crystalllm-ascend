#!/usr/bin/env bash
# Single-node baseline, capture, and rank-compressed replay of the same LM.
set -euo pipefail

if (( $# < 1 )); then
    echo 'Usage: bash ascend/run_native_lm.sh NEW_OUTPUT_DIR [model options]' >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
backend=${BACKEND:-hccl}
example=${EXAMPLE:-tiny_lm}
case "$example" in
    tiny_lm) collective_flags=() ;;
    tiny_moe) collective_flags=(--collectives mixed) ;;
    *) echo 'EXAMPLE must be tiny_lm or tiny_moe.' >&2; exit 2 ;;
esac
logical=${LOGICAL_RANKS:-8}
read -r -a physical_counts <<< "${REPLAY_RANKS:-5 2}"
if [[ ! $logical =~ ^[1-9][0-9]*$ ]] || (( logical < 3 )); then
    echo 'LOGICAL_RANKS must be at least 3.' >&2
    exit 2
fi
for physical in "${physical_counts[@]}"; do
    if [[ ! $physical =~ ^[1-9][0-9]*$ ]] || (( physical < 2 || physical >= logical )); then
        echo 'Each REPLAY_RANKS value must be at least 2 and below LOGICAL_RANKS.' >&2
        exit 2
    fi
done

mkdir -p -- "$(dirname -- "$1")"
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
shift
entry=(bash "$root/crystalllm/scripts/crystalllm" run --backend "$backend" "${collective_flags[@]}")
training=(--train-script-path "$root/ascend/examples/$example.py")
compare=(python "$root/ascend/examples/compare_tiny_lm.py" "$out/baseline")
for mode in baseline capture; do
    "${entry[@]}" "$mode" --nproc-per-node "$logical" "${training[@]}" --trace-dir "$out/trace" \
        -- --output-dir "$out/$mode" "$@"
done
"${compare[@]}" "$out/capture" --output "$out/check-capture.json"
for physical in "${physical_counts[@]}"; do
    "${entry[@]}" emulate --nproc-per-node "$physical" "${training[@]}" --trace-dir "$out/trace" \
        -- --output-dir "$out/emulate-$physical" "$@"
    "${compare[@]}" "$out/emulate-$physical" --output "$out/check-$physical.json"
done

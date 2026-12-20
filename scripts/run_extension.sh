#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "$1" in
    bit|stanet) module=scripts.compare_upstream; args=("$1");;
    alignment) module=scripts.improve_alignment; args=();;
    oscd) module=scripts.train_oscd; args=();;
    vlm) module=scripts.train_mask_vlm; args=();;
    *) exit 2;;
esac
run="artifacts/extensions/$1"
mkdir -p "$run"
exec 9>"$run/worker.lock"
flock -n 9
echo "$$" > "$run/pid"
rm -f "$run/exit"
trap 'printf "%s\n" "$?" > "$run/exit"' EXIT
trap 'exit 143' TERM INT
export PYTHONUNBUFFERED=1
export LD_PRELOAD=/opt/conda/envs/khj/lib/libstdc++.so.6
export PYTHONPATH="artifacts/extensions/vendor/python:artifacts/vlm-prep/vendor${PYTHONPATH:+:$PYTHONPATH}"
(
    flock 8
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free > 43000 ))
    date -u +%FT%TZ > "$run/gpu-started"
    scripts/monitor_change_gpu.sh >>"$run/gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
    /opt/conda/envs/khj/bin/python -m "$module" "${args[@]}"
) 8</workspace/khj/final/.cache/stage2-gpu.lock

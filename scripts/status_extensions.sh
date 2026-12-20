#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=artifacts/extensions
for task in bit stanet alignment oscd vlm; do
    run="$root/$task"
    [[ -f "$run/pid" ]] || continue
    printf '%s PID %s\n' "$task" "$(cat "$run/pid")"
    if [[ -f "$run/exit" ]]; then cat "$run/exit"; else ps -p "$(cat "$run/pid")" -o stat=,args= || true; fi
    [[ ! -f "$run/gpu-started" ]] || cat "$run/gpu-started"
    [[ ! -f "$run/job.log" ]] || tail -3 "$run/job.log"
done
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv

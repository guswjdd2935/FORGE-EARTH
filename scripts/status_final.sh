#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=artifacts/final-study
for task in vlm vision oscd; do
    folder="$root/$task"
    if [[ -f "$folder/pid" ]]; then
        printf '%s PID %s\n' "$task" "$(cat "$folder/pid")"
        if [[ -f "$folder/exit" ]]; then cat "$folder/exit"; else ps -p "$(cat "$folder/pid")" -o stat=,args= || true; fi
    fi
    [[ ! -f "$folder/job.log" ]] || tail -c 600 "$folder/job.log"
    printf '\n'
done
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv

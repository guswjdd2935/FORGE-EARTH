#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
report() {
    local label=$1 root=$2 prefix=$3
    if [[ ! -f "$root/${prefix}pid" ]]; then return; fi
    local pid
    pid=$(cat "$root/${prefix}pid")
    printf '\n%s PID %s\n' "$label" "$pid"
    if [[ -f "$root/${prefix}exit" ]]; then
        printf 'exit=%s\n' "$(cat "$root/${prefix}exit")"
    else
        ps -p "$pid" -o stat=,args= || true
    fi
}
report 'Change training' artifacts/change-training ''
report 'VLM preparation' artifacts/vlm-prep ''
report 'VLM smoke' artifacts/vlm-prep 'smoke.'
rg 'epoch|^ssl' artifacts/change-training/job.log | tail -4 || true
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=artifacts/change-detection
for job in download pipeline; do
    prefix=
    [[ "$job" != download ]] || prefix=download.
    [[ -f "$run/${prefix}pid" ]] || continue
    pid=$(cat "$run/${prefix}pid")
    printf '%s PID %s\n' "$job" "$pid"
    if [[ -f "$run/${prefix}exit" ]]; then
        printf 'exit=%s\n' "$(cat "$run/${prefix}exit")"
    else
        ps -p "$pid" -o stat=,args= || true
    fi
done
ls -lh datasets/levir-cd
tail -12 "$run/pipeline.log"

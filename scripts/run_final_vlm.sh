#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=artifacts/final-study/vlm
mkdir -p "$run"
exec 9>"$run/worker.lock"
flock -n 9
echo "$$" > "$run/pid"
rm -f "$run/exit"
trap 'printf "%s\n" "$?" > "$run/exit"' EXIT
export PYTHONUNBUFFERED=1
export PYTHONPATH="artifacts/vlm-prep/vendor${PYTHONPATH:+:$PYTHONPATH}"
export LD_PRELOAD=/opt/conda/envs/khj/lib/libstdc++.so.6
(
  flock -n 8
  scripts/monitor_change_gpu.sh >>"$run/gpu.csv" &
  monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
  /opt/conda/envs/khj/bin/python -m scripts.final_vlm
) 8</workspace/khj/final/.cache/stage2-gpu.lock

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=artifacts/change-training
mkdir -p "$run"
exec 9>"$run/worker.lock"
flock -n 9
date -u +%FT%TZ > "$run/started"
echo "$$" > "$run/pid"
rm -f "$run/exit"
trap 'printf "%s\n" "$?" > "$run/exit"' EXIT
trap 'exit 143' TERM INT
export PYTHONUNBUFFERED=1
eval "$(/opt/conda/bin/conda shell.bash hook)"
conda activate khj
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
python -m unittest discover -s tests -v
python -c 'from scripts.train_change import prepare; prepare()'
(
    flock -n 8
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free > 43000 ))
    scripts/monitor_change_gpu.sh >>"$run/gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
    python -m scripts.train_change
) 8</workspace/khj/final/.cache/stage2-gpu.lock

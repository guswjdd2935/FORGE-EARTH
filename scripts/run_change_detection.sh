#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=artifacts/change-detection
mkdir -p "$run"
exec 9>"$run/pipeline.lock"
flock -n 9
printf '%s\n' "$$" > "$run/pid"
date -u +%FT%TZ > "$run/started"
rm -f "$run/exit"
trap 'printf "%s\n" "$?" > "$run/exit"' EXIT
trap 'exit 143' TERM INT
[[ ! -s "$run/metrics.json" ]] || exit 0
export PYTHONUNBUFFERED=1
eval "$(/opt/conda/bin/conda shell.bash hook)"
conda activate khj
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
python -m unittest discover -s tests -v
if [[ -e "$run/download.pid" ]]; then
    while ! flock -n 7; do sleep 5; done 7<"$run/download.lock"
fi
scripts/fetch_levir.sh
(
    flock -n 8
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < 44000 )); then echo "GPU resources currently in use"; exit 1; fi
    scripts/monitor_change_gpu.sh >>"$run/gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
    python -m scripts.change_detection
) 8</workspace/khj/final/.cache/stage2-gpu.lock

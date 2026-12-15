#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=artifacts/vlm-prep
exec 9>"$run/smoke.lock"
flock -n 9
echo "$$" > "$run/smoke.pid"
rm -f "$run/smoke.exit"
trap 'printf "%s\n" "$?" > "$run/smoke.exit"' EXIT
trap 'exit 143' TERM INT
while [[ ! -f "$run/exit" || ! -f artifacts/change-training/exit ]]; do sleep 30; done
[[ $(cat "$run/exit") == 0 && $(cat artifacts/change-training/exit) == 0 ]]
(
    flock -n 8
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free > 43000 ))
    PYTHONUNBUFFERED=1 PYTHONPATH="$run/vendor${PYTHONPATH:+:$PYTHONPATH}" \
    LD_PRELOAD=/opt/conda/envs/khj/lib/libstdc++.so.6 /opt/conda/envs/khj/bin/python -m scripts.vlm_smoke smoke
) 8</workspace/khj/final/.cache/stage2-gpu.lock

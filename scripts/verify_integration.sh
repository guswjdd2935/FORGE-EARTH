#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=artifacts/final-study/integration
mkdir -p "$run"
exec 9>"$run/worker.lock"
flock -n 9
echo "$$" > "$run/pid"
rm -f "$run/exit"
trap 'printf "%s\n" "$?" > "$run/exit"' EXIT
while [[ ! -f artifacts/final-study/vlm/exit || ! -f artifacts/final-study/vision/exit ]]; do sleep 30; done
[[ $(cat artifacts/final-study/vlm/exit) == 0 && $(cat artifacts/final-study/vision/exit) == 0 ]]
export PYTHONPATH="artifacts/vlm-prep/vendor${PYTHONPATH:+:$PYTHONPATH}"
export LD_PRELOAD=/opt/conda/envs/khj/lib/libstdc++.so.6
python=/opt/conda/envs/khj/bin/python
"$python" - <<'PY'
import json
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from io import BytesIO
root=Path("artifacts/final-study")
identity=json.loads((root/"vlm/split.json").read_text())["test"][0]
with ZipFile("datasets/levir-cc/source.zip") as source:
    paths={tuple(Path(n).parts[-2:]):n for n in source.namelist() if n.endswith((".png",".jpg"))}
    for stamp in ("A","B"):
        with Image.open(BytesIO(source.read(paths[(stamp,identity)]))) as image:
            image.convert("RGB").save(root/"integration"/f"{stamp}.png")
PY
(
    flock 8
    "$python" -m scripts.infer_change "$run/A.png" "$run/B.png" --output "$run" --adapter artifacts/final-study/vlm/adapter
) 8</workspace/khj/final/.cache/stage2-gpu.lock

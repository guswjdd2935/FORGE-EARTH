#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=artifacts/vlm-prep
mkdir -p "$out" datasets/levir-cc
exec 9>"$out/worker.lock"
flock -n 9
echo "$$" > "$out/pid"
rm -f "$out/exit"
trap 'printf "%s\n" "$?" > "$out/exit"' EXIT
trap 'exit 143' TERM INT
export PYTHONUNBUFFERED=1
export LD_PRELOAD=/opt/conda/envs/khj/lib/libstdc++.so.6
python=/opt/conda/envs/khj/bin/python
if [[ ! -s datasets/levir-cc/captions.json ]]; then
  curl -fLsS --retry 2 --max-time 90 -o datasets/levir-cc/captions.tmp https://raw.githubusercontent.com/Chen-Yang-Liu/RSICC/d1505e514c450c3728782ca723e82761e70bafd3/Levir_CC_dataset/LevirCCcaptions.json
  mv datasets/levir-cc/captions.tmp datasets/levir-cc/captions.json
fi
"$python" -m scripts.vlm_smoke prepare
"$python" -m pip install --no-deps --target "$out/vendor" 'peft==0.19.1' 'accelerate==1.13.0'
if [[ ! -s datasets/levir-cc/source.zip ]]; then
  curl -fL --retry 2 --max-time 2400 -C - -o datasets/levir-cc/source.zip.partial 'https://huggingface.co/datasets/lcybuaa/LEVIR-CC/resolve/881887bfc8a0f856f9059bcedf74c388e0d92ad7/Levir-CC-dataset.zip?download=true'
  echo 'e05d38c0fdfda8c9b2048d314e5f95974d8b81e1b9f83f107acc39d55015e130  datasets/levir-cc/source.zip.partial' | sha256sum -c -
  mv datasets/levir-cc/source.zip.partial datasets/levir-cc/source.zip
fi
"$python" -m scripts.vlm_smoke download

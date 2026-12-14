#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run=artifacts/change-detection
data=datasets/levir-cd
mkdir -p "$run" "$data"
exec 9>"$run/download.lock"
flock -n 9
printf '%s\n' "$$" > "$run/download.pid"
date -u +%FT%TZ > "$run/download.started"
rm -f "$run/download.exit"
trap 'printf "%s\n" "$?" > "$run/download.exit"' EXIT
trap 'exit 143' TERM INT
base=https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/6a6bb0a5b389403d81c05e33bf08bc0b9e5f13a6
while read -r split sha; do
    out="$data/$split.zip"
    if [[ -f "$out" ]]; then
        printf '%s  %s\n' "$sha" "$out" | sha256sum -c -
        continue
    fi
    echo "Downloading $split"
    curl --fail --location --retry 2 --retry-max-time 160 --connect-timeout 20 --max-time 2400 \
         --continue-at - --output "$out.partial" "$base/$split.zip?download=true"
    printf '%s  %s\n' "$sha" "$out.partial" | sha256sum -c -
    mv -- "$out.partial" "$out"
done <<'CHECKSUMS'
val 0739bb257b0237631e58d196da6530bc82ff2eb5acb8056cd8444d2f94d058c7
train ee3a65a73d2ae88f691ff342a7124f8c8b573eb9b9ec1dd67582ebde3fa87625
test 0bdf73ebd220f392fd58dea8b6cb0e369a8d8d2f59c29827d2349178e3131287
CHECKSUMS

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=artifacts/extensions/vendor
mkdir -p "$root"
for name in BIT_CD STANet; do
    if [[ ! -d "$root/$name/.git" ]]; then
        git clone "https://github.com/justchenhao/$name.git" "$root/$name"
    fi
done
git -C "$root/BIT_CD" checkout --detach adcd7aea6f234586ffffdd4e9959404f96271711
git -C "$root/STANet" checkout --detach 6152d72f55df00a43d341580970be7a58c6b0cd5

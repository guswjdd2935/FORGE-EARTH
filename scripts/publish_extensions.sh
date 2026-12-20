#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=artifacts/extensions
exec 9>"$root/publish.lock"
flock -n 9
echo "$$" > "$root/publish.pid"
trap 'printf "%s\n" "$?" > "$root/publish.exit"' EXIT
for task in bit stanet alignment oscd vlm; do
    while [[ ! -f "$root/$task/exit" ]]; do sleep 30; done
done
/opt/conda/envs/khj/bin/python scripts/report_extensions.py
git add docs/EXTENSIONS.md docs/results/extensions.json
git diff --cached --check
if ! git diff --cached --quiet; then
    git -c user.name='FORGE Development' -c user.email='forge-dev@users.noreply.github.com' commit -m 'docs: publish extension experiment measurements'
fi
git push origin main

#!/usr/bin/env bash
# Publish only aggregate research results after the jobs have reached terminal states.
set -euo pipefail
cd "$(dirname "$0")/.."
root=artifacts/final-study
exec 9>"$root/publish.lock"
flock -n 9
echo "$$" > "$root/publish.pid"
trap 'printf "%s\n" "$?" > "$root/publish.exit"' EXIT
while [[ ! -f "$root/vlm/exit" || ! -f "$root/vision/exit" || ! -f "$root/integration/exit" ]]; do
    sleep 30
done
/opt/conda/envs/khj/bin/python scripts/report_final.py
LD_PRELOAD=/opt/conda/envs/khj/lib/libstdc++.so.6 /opt/conda/envs/khj/bin/python scripts/plot_results.py
git add docs/RESULTS.md docs/results/summary.json docs/results/*.png
git diff --cached --check
if ! git diff --cached --quiet; then
    git -c user.name='FORGE Development' -c user.email='forge-dev@users.noreply.github.com' commit -m 'docs: publish completed research measurements'
fi
git push origin main

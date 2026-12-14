#!/usr/bin/env bash
set -euo pipefail
exec nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1

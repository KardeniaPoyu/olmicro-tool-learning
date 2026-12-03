#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest="${1:-replay}"
mkdir -p "$dest"
python3 task.py
for step in 1000 81000 161186; do
    ./cpu.sh run.py "$step" --out "$dest" >"$dest/s$step.log" 2>&1
done
python3 analyze.py --out "$dest"

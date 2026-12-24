#!/usr/bin/env bash
# Matched-update control. Run in a new directory with the scale environment activated.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_DISABLE_XET=1
export HF_HOME="$PWD/.hf"
test ! -e "$HF_HOME"
test "$(df -Pk . | awk 'NR==2 {print $4}')" -gt 18000000
python -u experiments/folk/train.py --control
python -c 'import json;from pathlib import Path;r=json.loads(Path("control-output/report.json").read_text());assert len(r["folds"])==5 and "long_hymns" in r["free"]'
python -c 'import shutil;shutil.rmtree(".hf")'

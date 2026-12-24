#!/usr/bin/env bash
# Run in a new directory with the scale environment activated. Pass --counted for the second run.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_DISABLE_XET=1
export HF_HOME="$PWD/.hf" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
test ! -e "$HF_HOME"
test "$(df -Pk . | awk 'NR==2 {print $4}')" -gt 18000000
python -u experiments/rhythm/train.py "$@"
python -c 'import shutil;shutil.rmtree(".hf")'

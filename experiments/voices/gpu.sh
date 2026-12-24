#!/usr/bin/env bash
# Run in a new directory with the scale environment activated. Pass train_moments, band or songs for the later studies.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_DISABLE_XET=1
export HF_HOME="$PWD/.hf" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
trap 'rm -rf "$HF_HOME"' EXIT
test "$(df -Pk . | awk 'NR==2 {print $4}')" -gt 18000000
case "${1:-train}" in
  band) python -u experiments/band/train.py ;;
  songs) python -u experiments/band/train.py songs ;;
  *) python -u "experiments/voices/${1:-train}.py" ;;
esac

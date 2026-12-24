#!/usr/bin/env bash
set -euo pipefail
if [[ -e .venv || -e outputs || -e .hf ]]; then
    echo "Use a fresh GPU workspace with no existing .venv, outputs or .hf" >&2
    exit 1
fi
export HF_HUB_DISABLE_XET=1 PYTHONPATH="$PWD/src"
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r experiments/scale/requirements.txt
mkdir -p outputs
uv pip freeze --python .venv/bin/python > outputs/environment.txt
for size in 4 1.7 0.6 8; do
    export HF_HOME="$PWD/.hf/$size"
    flags=()
    if [[ "$size" == 8 ]]; then flags+=(--checkpoint); fi
    .venv/bin/python experiments/scale/train.py "$size" "${flags[@]}"
    .venv/bin/python -c 'import os,shutil;from pathlib import Path;p=Path(os.environ["HF_HOME"]);assert p.parent==Path.cwd()/".hf";shutil.rmtree(p)'
done

"""Store Qwen for this Mac with the same rounding the adapter was trained on.

Training used bitsandbytes NF4: blocks of 64 weights, each scaled by its largest value and rounded
to one of 16 levels. MLX has no NF4, and an adapter trained on NF4 does worse on MLX's own 4-bit
rounding. So round every linear layer to NF4 first, then store those values in 6 bits.

    .venv-live/bin/python app/prepare_model.py <Qwen3-8B-Base folder> runs/live/qwen
"""

import sys
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx_lm.utils import load, quantize_model, save

LEVELS = [-1.0, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.0910500, 0.0]
LEVELS += [0.0795530, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.5626170, 0.7229568, 1.0]


def nf4(weight):
    levels = mx.array(LEVELS)
    edges = (levels[1:] + levels[:-1]) / 2
    blocks = weight.astype(mx.float32).reshape(-1, 64)
    scale = mx.maximum(mx.abs(blocks).max(axis=1, keepdims=True), 1e-12)
    # Count the boundaries below each value: that is the index of its nearest level.
    index = sum((blocks / scale > e).astype(mx.uint8) for e in edges)
    return (levels[index] * scale).reshape(weight.shape).astype(weight.dtype)


def main():
    source, dest = map(Path, sys.argv[1:])
    model, tok, config = load(str(source), lazy=True, return_config=True)
    for layer in model.layers:
        for _, module in layer.named_modules():
            if isinstance(module, nn.Linear):
                module.weight = nf4(module.weight)

    def bits(path, _):
        # Embeddings and the output layer were not rounded in training.
        wide = "embed_tokens" in path or "lm_head" in path
        return {"group_size": 64, "bits": 8 if wide else 6}

    model, config = quantize_model(model, config, 64, 6, quant_predicate=bits)
    save(dest, source, model, tok, config)


if __name__ == "__main__":
    main()

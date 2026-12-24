"""Rewrite a PEFT LoRA adapter in the layout mlx-lm loads. The numbers do not change.

.venv-live/bin/python app/convert_adapter.py runs/moments/pass3 runs/live/adapter
"""

import json
import re
import sys
from pathlib import Path

import mlx.core as mx


def main():
    source, dest = map(Path, sys.argv[1:])
    config = json.loads((source / "adapter_config.json").read_text())
    if config["bias"] != "none" or config["use_dora"] or config["use_rslora"]:
        raise ValueError("Only plain LoRA is supported")
    out, layers = {}, set()
    for name, value in mx.load(str(source / "adapter_model.safetensors")).items():
        m = re.fullmatch(
            r"base_model\.model\.(model\.layers\.(\d+)\..+)\.lora_([AB])\.weight", name
        )
        if not m:
            raise ValueError(f"Unexpected weight {name}")
        layers.add(int(m[2]))
        out[f"{m[1]}.lora_{m[3].lower()}"] = mx.contiguous(value.T)
    dest.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(dest / "adapters.safetensors"), out)
    settings = {
        "fine_tune_type": "lora",
        "num_layers": len(layers),
        "lora_parameters": {
            "rank": config["r"],
            "scale": config["lora_alpha"] / config["r"],
            "dropout": 0.0,
            "keys": [f"self_attn.{m}" for m in sorted(config["target_modules"])],
        },
    }
    (dest / "adapter_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(len(out), "weights in", len(layers), "layers")


if __name__ == "__main__":
    main()

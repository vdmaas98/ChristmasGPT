#!/bin/sh
set -eu
rev=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
mkdir -p checkpoints/qwen
for f in config.json generation_config.json tokenizer.json tokenizer_config.json merges.txt vocab.json LICENSE model.safetensors; do
    dest=checkpoints/qwen/$f
    if [ ! -f "$dest" ]; then
        curl -fsSL --retry 3 "https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/$rev/$f" -o "$dest.part"
        mv "$dest.part" "$dest"
    fi
done

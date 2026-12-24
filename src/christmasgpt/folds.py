"""Repeat the fixed pilot recipe across all five development folds."""

import json
from pathlib import Path

import torch
from transformers import BartForConditionalGeneration, BartTokenizerFast

from christmasgpt.pilot import CONFIG, ROOT, evaluate, prepare, train


def main():
    torch.set_num_threads(4)
    tokenizer = BartTokenizerFast.from_pretrained(ROOT)
    folds = []
    for fold in range(5):
        data = prepare(tokenizer, fold)
        val = data["validation"]
        result = {"fold": fold, "split": {k: [r["id"] for r in v] for k, v in data.items()}}
        for name in ("frozen", "christmas", "hymns"):
            model = BartForConditionalGeneration.from_pretrained(ROOT, local_files_only=True)
            model.requires_grad_(False)
            if name == "frozen":
                result[name] = [{"validation": evaluate(model, tokenizer, val)}]
            else:
                result[name] = train(model, tokenizer, data[name], val)
            del model
        folds.append(result)
        print(
            fold,
            [result[k][-1]["validation"]["body"] for k in ("frozen", "christmas", "hymns")],
            flush=True,
        )
    Path("results/bart-folds.json").write_text(
        json.dumps(
            {"config": {k: v for k, v in CONFIG.items() if k != "fold"}, "folds": folds}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

"""Compare the saved adapter against the base on free and loop-limited continuations."""

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from christmasgpt.grammar import Bars


def main():
    torch.set_num_threads(4)
    root = Path("runs/qwen")
    report = json.loads((root / "report.json").read_text())
    tok = AutoTokenizer.from_pretrained("checkpoints/qwen")
    model = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained("checkpoints/qwen", torch_dtype=torch.float32),
        root / "adapter",
    ).eval()
    tokens = tok(report["prompt"], return_tensors="pt")
    length = tokens.input_ids.shape[1]
    header = report["prompt"].split("ABC:\n")[1]

    def sample(rule):
        torch.manual_seed(report["seed"])
        ids = model.generate(
            **tokens,
            prefix_allowed_tokens_fn=rule,
            do_sample=True,
            top_k=0,
            top_p=0.9,
            max_new_tokens=64 if rule else 128,
            num_return_sequences=3,
            pad_token_id=tok.eos_token_id,
        )
        return [
            header
            + tok.decode(s[length:], skip_special_tokens=True).strip()
            + ("]" if rule else "")
            + "\n"
            for s in ids
        ]

    for name, rule in [("loop", Bars(tok, length, break_loops=True)), ("free", None)]:
        with model.disable_adapter():
            report["samples"]["base_" + name] = sample(rule)
        report["samples"]["lora_" + name] = sample(rule)
        Path("results/qwen.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

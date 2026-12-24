"""Run from repository root with PYTHONPATH=src."""

import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from christmasgpt.grammar import Bars

ROOT = "checkpoints/qwen"
OUT = Path("runs/qwen")
SEED = 42


def example(tok, row, prompt):
    prefix = tok.encode(prompt + "\nABC:\n")
    target = tok.encode(row["abc"].strip()) + [tok.eos_token_id]
    return torch.tensor([prefix + target]), torch.tensor([[-100] * len(prefix) + target])


def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(ROOT)
    base = AutoModelForCausalLM.from_pretrained(ROOT, torch_dtype=torch.float32)
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(
            range(base.config.num_hidden_layers - 4, base.config.num_hidden_layers)
        ),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, config)
    pilot = json.loads(Path("results/bart-adaptation.json").read_text())
    rows = {
        r["id"]: r
        for r in map(json.loads, Path("data/processed/manifest.jsonl").read_text().splitlines())
    }

    def dataset(key):
        return [example(tok, rows[r["id"]], r["prompt"]) for r in pilot["split"][key]]

    train, val = dataset("christmas"), dataset("validation")
    OUT.mkdir(exist_ok=False, parents=True)
    stats = {
        "model": "Qwen/Qwen3-0.6B-Base",
        "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "seed": SEED,
        "parameters": model.get_nb_trainable_parameters(),
        "device": "cpu",
        "aws_usd": 0,
        "lr": 0.0002,
        "manifest": pilot["manifest"],
        "split": {k: pilot["split"][k] for k in ("christmas", "validation")},
        "history": [],
        "samples": {},
    }
    print(stats["parameters"], flush=True)
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=stats["lr"])
    rng = random.Random(SEED)
    start = time.monotonic()

    def loss(pair):
        x, y = pair
        return model(input_ids=x, labels=y, use_cache=False).loss

    for epoch in range(4):
        losses = []
        if epoch:
            model.train()
            rng.shuffle(train)
            for i, pair in enumerate(train):
                value = loss(pair)
                losses.append(value.item())
                (value / 4).backward()
                if (i + 1) % 4 == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optim.step()
                    optim.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            validation = [loss(pair).item() for pair in val]
        stats["history"].append(
            {
                "epoch": epoch,
                "losses": losses,
                "validation": validation,
                "nll": sum(validation) / len(val),
                "elapsed": time.monotonic() - start,
            }
        )
        print(epoch, stats["history"][-1]["nll"], time.monotonic() - start, flush=True)
        (OUT / "report.json").write_text(json.dumps(stats, indent=2))
    model.save_pretrained(OUT / "adapter")
    header = "X:1\nM:4/4\nL:1/4\nQ:1/4=100\nK:C\n"
    prompt = pilot["prompts"][1] + "\nABC:\n" + header
    stats["prompt"] = prompt
    tokens = tok(prompt, return_tensors="pt")
    length = tokens.input_ids.shape[1]
    grammar = Bars(tok, length)

    def sample():
        torch.manual_seed(SEED)
        seq = model.generate(
            **tokens,
            prefix_allowed_tokens_fn=grammar,
            do_sample=True,
            top_k=0,
            top_p=0.9,
            max_new_tokens=64,
            num_return_sequences=3,
            pad_token_id=tok.eos_token_id,
        )
        return [
            header + tok.decode(s[length:], skip_special_tokens=True).strip() + "]\n" for s in seq
        ]

    with model.disable_adapter():
        stats["samples"]["base"] = sample()
    stats["samples"]["lora"] = sample()
    (OUT / "report.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()

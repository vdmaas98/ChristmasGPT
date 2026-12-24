"""Paired warm starts for five-fold Qwen3-8B adaptation."""

import hashlib
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from experiments.scale.train import (
    PROMPT,
    REVISIONS,
    SEED,
    encode,
    evaluate,
    forward,
    generate,
    load_model,
)

DEST = Path("transfer-output")
REPO = "Qwen/Qwen3-8B-Base"


def batches(keys, steps):
    rng = random.Random(SEED)
    keys = keys.copy()
    pending = []
    for _ in range(steps):
        if len(pending) < 4:
            rng.shuffle(keys)
            pending.extend(keys)
        yield pending[:4]
        pending = pending[4:]


def final_batches(keys):
    rng = random.Random(SEED)
    keys = keys.copy()
    for _ in range(3):
        rng.shuffle(keys)
        for indices in torch.tensor_split(torch.arange(len(keys)), 5):
            yield [keys[i] for i in indices.tolist()]


def main():
    start = time.monotonic()
    path = Path("runs/transfer-input.json")
    source = json.loads(path.read_text())
    DEST.mkdir(exist_ok=False)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISIONS["8"])
    data = {uid: encode(tok, r) for uid, r in source["rows"].items()}
    model = load_model(REPO, REVISIONS["8"], True)
    params = [p for p in model.parameters() if p.requires_grad]
    report = {
        "repo": REPO,
        "revision": REVISIONS["8"],
        "seed": SEED,
        "prompt": PROMPT,
        "manifest": source["manifest"],
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "trainable": sum(p.numel() for p in params),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "lr": 1e-4,
        "weight_decay": 0.01,
        "folds": [],
        "samples": {},
    }

    def snapshot():
        return [p.detach().clone() for p in params]

    def fit(weights, schedule):
        torch.manual_seed(SEED)
        with torch.no_grad():
            for p, p0 in zip(params, weights, strict=True):
                p.copy_(p0)
        model.train()
        optim = torch.optim.AdamW(params, lr=report["lr"], weight_decay=report["weight_decay"])
        history = []
        for ids in schedule:
            optim.zero_grad(set_to_none=True)
            batch = [data[k] for k in ids]
            value = forward(model, batch, tok.eos_token_id)[0].mean()
            value.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            history.append(
                {
                    "ids": ids,
                    "target_tokens": sum(len(seq) - begin for seq, begin, _ in batch),
                    "loss": value.item(),
                }
            )
        return history

    def save():
        report["elapsed"] = time.monotonic() - start
        report["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(len(report["folds"]), round(report["elapsed"]), report["peak_gib"], flush=True)

    initial = snapshot()
    report["hymns"] = fit(initial, batches(source["hymns"], 25))
    warm = snapshot()
    model.save_pretrained(DEST / "hymns")
    all_carols = [k for f in source["folds"] for k in f["validation"]]
    report["hymn_eval"] = evaluate(model, data, all_carols, tok.eos_token_id)
    save()
    for index, split in enumerate(source["folds"]):
        train = split["christmas"]
        val = split["validation"]
        fold = {"index": index, "split": split}
        for arm in ("transfer", "repeat"):
            result = {}
            if arm == "repeat":
                result["warmup"] = fit(initial, batches(train, 25))
                weights = snapshot()
            else:
                weights = warm
            result["final"] = fit(weights, final_batches(train))
            result["validation"] = evaluate(model, data, val, tok.eos_token_id)
            if index == 0:
                model.save_pretrained(DEST / arm)
                report["samples"][arm] = generate(model, tok)
            fold[arm] = result
            print(
                index,
                arm,
                sum(x["body"] for x in result["validation"].values()) / len(val),
                flush=True,
            )
        report["folds"].append(fold)
        save()


if __name__ == "__main__":
    main()

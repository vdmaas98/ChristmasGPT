"""Second four-voice study: moments side by side, a chord plan with countdown, three passes.

Starts from the same melody adapter and uses the same prompts, seeds and sampling settings as
experiments/voices/train.py. The pass with the lowest loss on validation pieces is sampled.
"""

import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from christmasgpt.voices import read_moments, score
from experiments.scale.train import REVISIONS, SEED, encode, evaluate, forward, load_model
from experiments.voices.train import REPO, sample

DEST = Path("moments-output")
PEAK = 2e-4


def main():
    start = time.monotonic()
    path = Path("runs/moments-input.json")
    source = json.loads(path.read_text())
    DEST.mkdir(exist_ok=False)
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISIONS["8"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    data = {uid: encode(tok, r) for uid, r in source["rows"].items()}
    model = load_model(REPO, REVISIONS["8"], True)
    params = [p for p in model.parameters() if p.requires_grad]
    status = set_peft_model_state_dict(model, load_file("runs/melody.safetensors"))
    if status.unexpected_keys or any("lora_" in k for k in status.missing_keys):
        raise ValueError("Adapter mismatch")
    report = {
        "repo": REPO,
        "revision": REVISIONS["8"],
        "seed": SEED,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "peak_lr": PEAK,
        "training": [],
        "validation": [],
        "samples": {},
    }

    def save(label):
        report["elapsed"] = time.monotonic() - start
        report["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(label, round(report["elapsed"]), round(report["peak_gib"], 1), flush=True)

    schedule = []
    for i, ids in enumerate(source["passes"]):
        ids = sorted(ids, key=lambda k: len(data[k][0]))
        groups = [ids[j : j + 8] for j in range(0, len(ids), 8)]
        random.Random(SEED + i).shuffle(groups)
        schedule.append(groups)
    total = sum(map(len, schedule))
    optim = torch.optim.AdamW(params, lr=PEAK, weight_decay=0.01)
    torch.manual_seed(SEED)
    best, step = None, 0
    for i, groups in enumerate(schedule):
        model.train()
        for group in groups:
            step += 1
            rate = min(1, step / 10) * (0.05 + 0.475 * (1 + math.cos(math.pi * step / total)))
            for g in optim.param_groups:
                g["lr"] = PEAK * rate
            optim.zero_grad(set_to_none=True)
            batch = [data[k] for k in group]
            limit = max(1, 3200 // max(len(s[0]) for s in batch))
            value = 0.0
            for j in range(0, len(batch), limit):
                loss = forward(model, batch[j : j + limit], tok.eos_token_id)[0].sum() / len(batch)
                loss.backward()
                value += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            report["training"].append({"pass": i, "ids": group, "loss": value})
            if step % 16 == 0:
                print("step", step, total, round(value, 3), flush=True)
        torch.cuda.empty_cache()
        scores = {}
        for k in source["validation"]:
            scores |= evaluate(model, data, [k], tok.eos_token_id)
        mean = sum(s["body"] for s in scores.values()) / len(scores)
        report["validation"].append({"mean": mean, "pieces": scores})
        model.save_pretrained(DEST / f"pass{i + 1}")
        save(f"pass {i + 1} validation {mean:.4f}")
        if best is None or mean < best[0]:
            best = (mean, i + 1, [p.detach().clone() for p in params])
    with torch.no_grad():
        for p, p0 in zip(params, best[2], strict=True):
            p.copy_(p0)
    report["sampled_pass"] = best[1]
    report["samples"]["moments"] = sample(model, tok, 4, 1000)
    marks = [
        score(s["prompt"], s["text"], s["ended"], read_moments)
        for s in report["samples"]["moments"]
    ]
    counts = [sum(m[k] for m in marks) for k in ("valid", "musical")]
    save(f"moments: {counts[0]} valid, {counts[1]} musical of {len(marks)}")


if __name__ == "__main__":
    main()

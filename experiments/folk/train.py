"""One pass over Essen, then the unchanged hymn and grouped Christmas stages.

With --control the first stage repeats the 100 hymns for the same number of updates.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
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
from experiments.transfer.train import REPO, batches, final_batches

PROMPTS = [
    f"This is a traditional melody in the key of {k} in {m} time.\nABC:\n"
    for k, m in (("C", "4/4"), ("G", "3/4"), ("F", "4/4"), ("D", "6/8"))
]


@torch.inference_mode()
def free(model, tok):
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    batch = tok(PROMPTS, padding=True, return_tensors="pt").to("cuda")
    n = batch.input_ids.shape[1]
    result = []
    for seed in (42, 43):
        torch.manual_seed(seed)
        ids = model.generate(
            **batch,
            do_sample=True,
            temperature=1.0,
            top_p=0.9,
            top_k=0,
            num_return_sequences=2,
            max_new_tokens=384,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
        )
        for i, s in enumerate(ids[:, n:]):
            result.append(
                {
                    "prompt": PROMPTS[i // 2],
                    "seed": seed,
                    "draw": i % 2,
                    "ended": bool((s == tok.eos_token_id).any()),
                    "text": tok.decode(s, skip_special_tokens=True),
                }
            )
    return result


def repeated(keys, steps, size=8):
    """Successive seeded shuffles, so each tune appears about equally often."""
    rng = random.Random(SEED)
    stream = []
    while len(stream) < steps * size:
        keys = keys.copy()
        rng.shuffle(keys)
        stream.extend(keys)
    return [stream[i * size : (i + 1) * size] for i in range(steps)]


def main(control=False):
    first, arm = ("repeated", "long_hymns") if control else ("folk", "expanded")
    dest = Path("control-output" if control else "folk-output")
    start = time.monotonic()
    path = Path("runs/folk-input.json")
    source = json.loads(path.read_text())
    dest.mkdir(exist_ok=False)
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
        "free": {},
    }

    def save():
        report["elapsed"] = time.monotonic() - start
        report["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(len(report["folds"]), round(report["elapsed"]), report["peak_gib"], flush=True)

    def fit(schedule, watch=None):
        torch.manual_seed(SEED)
        model.train()
        optim = torch.optim.AdamW(params, lr=report["lr"], weight_decay=report["weight_decay"])
        history = []
        for ids in schedule:
            optim.zero_grad(set_to_none=True)
            batch = [data[k] for k in ids]
            limit = max(1, 1650 // max(len(s[0]) for s in batch))
            loss = 0.0
            for j in range(0, len(batch), limit):
                part = batch[j : j + limit]
                value = forward(model, part, tok.eos_token_id)[0].sum() / len(batch)
                value.backward()
                loss += value.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            history.append(
                {
                    "ids": ids,
                    "target_tokens": sum(len(seq) - begin for seq, begin, _ in batch),
                    "loss": loss,
                }
            )
            if len(history) % 32 == 0:
                print(
                    first,
                    len(history),
                    round(time.monotonic() - start),
                    round(loss, 3),
                    flush=True,
                )
            if watch is not None and len(history) % 64 == 0:
                watch[len(history)] = evaluate(model, data, all_carols, tok.eos_token_id)
                model.train()
        return history

    all_carols = [k for f in source["folds"] for k in f["validation"]]
    ordered = sorted(source["folk"], key=lambda k: len(data[k][0]))
    groups = [ordered[i : i + 8] for i in range(0, len(ordered), 8)]
    random.Random(SEED).shuffle(groups)
    if control:
        report["checkpoints"] = {}
        groups = repeated(source["hymns"], len(groups))
    report[first] = fit(groups, report.get("checkpoints"))
    model.save_pretrained(dest / first)
    report[f"{first}_eval"] = evaluate(model, data, all_carols, tok.eos_token_id)
    save()
    report["hymns"] = fit(batches(source["hymns"], 25))
    warm = [p.detach().clone() for p in params]
    report["hymn_eval"] = evaluate(model, data, all_carols, tok.eos_token_id)
    for index, split in enumerate(source["folds"]):
        with torch.no_grad():
            for p, p0 in zip(params, warm, strict=True):
                p.copy_(p0)
        final = fit(final_batches(split["christmas"]))
        validation = evaluate(model, data, split["validation"], tok.eos_token_id)
        report["folds"].append(
            {"index": index, "split": split, "final": final, "validation": validation}
        )
        if index == 0:
            model.save_pretrained(dest / "transfer")
            report["samples"][arm] = generate(model, tok)
            report["free"][arm] = free(model, tok)
        save()
    if control:
        return
    old = Path("runs/previous.safetensors")
    adapter = load_file(str(old))
    if sum(t.numel() for t in adapter.values()) != report["trainable"]:
        raise ValueError("Adapter mismatch")
    status = set_peft_model_state_dict(model, adapter)
    if status.unexpected_keys or any("lora_" in k for k in status.missing_keys):
        raise ValueError("Failed to restore control")
    report["control_eval"] = evaluate(
        model, data, source["folds"][0]["validation"], tok.eos_token_id
    )
    report["free"]["control"] = free(model, tok)
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true")
    main(parser.parse_args().control)

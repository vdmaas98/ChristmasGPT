"""Does clean, consistent notation let Qwen3-8B keep time without constrained decoding?

base      the original model, given only the description
examples  the original model, shown three folk tunes in the clean notation
previous  the folk, hymn and carol recipe from the last study
folk      that recipe stopped after its folk stage
clean     folk, then a mixed hymn and carol stage, all in one integer notation
self      clean, then one pass over its own samples that passed the checker

With --counted only the last two arms run, on text that also states the running
beat position after every note. Those marks are removed before any check.
With --examples only the original model runs, shown the same three tunes with counts.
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

from christmasgpt.rhythm import accept, counted, plain
from experiments.scale.train import REVISIONS, SEED, encode, forward, load_model

REPO = "Qwen/Qwen3-8B-Base"
KEYS = ("C", "G", "F", "D")
METRES = ("4/4", "3/4", "2/4", "6/8")
KINDS = ("melody", "Christmas carol")


def prompts():
    return [
        f"This is a traditional {kind} in the key of {k} in {m} time."
        for kind in KINDS
        for m in METRES
        for k in KEYS
    ]


@torch.inference_mode()
def sample(model, tok, draws, seed, context="", limit=640, size=8):
    """Unconstrained sampling with the settings used in earlier studies."""
    model.eval()
    tok.padding_side = "left"
    out = []
    for i, start in enumerate(range(0, len(prompts()), size)):
        chunk = prompts()[start : start + size]
        batch = tok(
            [context + p + "\nABC:\n" for p in chunk], padding=True, return_tensors="pt"
        ).to("cuda")
        torch.cuda.empty_cache()
        torch.manual_seed(seed + i)
        ids = model.generate(
            **batch,
            do_sample=True,
            temperature=1.0,
            top_p=0.9,
            top_k=0,
            num_return_sequences=draws,
            max_new_tokens=limit,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
        )[:, batch.input_ids.shape[1] :]
        for j, s in enumerate(ids):
            raw = tok.decode(s, skip_special_tokens=True)
            row = {
                "prompt": chunk[j // draws],
                "draw": j % draws,
                "ended": bool((s == tok.eos_token_id).any()),
                "text": plain(raw),
            }
            if row["text"] != raw:
                row["raw"] = raw
            out.append(row)
    return out


def main(count=False, examples=False):
    start = time.monotonic()
    path = Path("runs/rhythm-input.json")
    source = json.loads(path.read_text())
    count = count or examples
    dest = Path("counted-output" if count else "rhythm-output")
    if examples:
        dest = Path("examples-output")
    dest.mkdir(exist_ok=False)
    label, limit = ("counted", 900) if count else ("clean", 640)
    style = counted if count else str
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISIONS["8"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    data = {uid: encode(tok, {**r, "abc": style(r["abc"])}) for uid, r in source["rows"].items()}
    model = load_model(REPO, REVISIONS["8"], True)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    report = {
        "repo": REPO,
        "revision": REVISIONS["8"],
        "seed": SEED,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "lr": 1e-4,
        "samples": {},
        "training": {},
    }

    def save(label):
        report["elapsed"] = time.monotonic() - start
        report["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(label, round(report["elapsed"]), round(report["peak_gib"], 1), flush=True)

    def fit(name, ids):
        """One pass in length-sorted groups of eight, in shuffled order."""
        torch.manual_seed(SEED)
        ids = sorted(ids, key=lambda k: len(data[k][0]))
        groups = [ids[i : i + 8] for i in range(0, len(ids), 8)]
        random.Random(SEED).shuffle(groups)
        model.train()
        optim = torch.optim.AdamW(params, lr=report["lr"], weight_decay=0.01)
        history = []
        for group in groups:
            optim.zero_grad(set_to_none=True)
            batch = [data[k] for k in group]
            limit = max(1, 1650 // max(len(s[0]) for s in batch))
            total = 0.0
            for j in range(0, len(batch), limit):
                part = batch[j : j + limit]
                loss = forward(model, part, tok.eos_token_id)[0].sum() / len(batch)
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            history.append({"ids": group, "loss": total})
            if len(history) % 32 == 0:
                print(name, len(history), round(total, 3), flush=True)
        report["training"][name] = history
        save(name)

    def evaluate(name, context="", size=8):
        report["samples"][name] = sample(model, tok, 4, 1000, context, limit, size)
        passed = sum(s["ended"] and accept(s["prompt"], s["text"]) for s in report["samples"][name])
        save(f"{name}: {passed}/128 pass the fast check")

    shown = [
        next(k for k in source["folk"] if m in source["rows"][k]["prompt"])
        for m in ("4/4", "3/4", "6/8")
    ]
    context = "".join(
        f"{source['rows'][k]['prompt']}\nABC:\n{style(source['rows'][k]['abc'])}{tok.eos_token}"
        for k in shown
    )
    # Fresh LoRA weights add nothing, so these arms are the original model.
    if examples:
        report["shown"] = shown
        evaluate("counted_examples", context, size=4)
        return
    if not count:
        report["shown"] = shown
        evaluate("base")
        evaluate("examples", context)
        for name in ("previous", "folk"):
            adapter = load_file(f"runs/{name}.safetensors")
            status = set_peft_model_state_dict(model, adapter)
            if status.unexpected_keys or any("lora_" in k for k in status.missing_keys):
                raise ValueError("Adapter mismatch")
            evaluate(name)

    with torch.no_grad():
        for p, p0 in zip(params, initial, strict=True):
            p.copy_(p0)
    rng = random.Random(SEED)
    fit(f"{label}_folk", source["folk"])
    # Rehearse folk while learning the smaller sets, so clean rhythm is not forgotten.
    small = source["hymns"] + 3 * source["carols"]
    fit(f"{label}_mixed", small + rng.sample(source["folk"], len(small)))
    model.save_pretrained(dest / label)
    evaluate(label)

    pool = [s for seed in (5000, 6000) for s in sample(model, tok, 4, seed, limit=limit)]
    kept = {}
    for s in pool:
        if s["ended"] and accept(s["prompt"], s["text"]):
            kept.setdefault(s["text"].strip(), s["prompt"])
    report["self"] = {"sampled": len(pool), "kept": len(kept)}
    save(f"self-training keeps {len(kept)}/{len(pool)}")
    if len(kept) < 32:
        return
    own = []
    for i, (abc, prompt) in enumerate(kept.items()):
        data[f"self-{i}"] = encode(tok, {"abc": style(abc), "prompt": prompt})
        own.append(f"self-{i}")
    final = f"{label}_self" if count else "self"
    fit(final, own + source["carols"] + rng.sample(source["folk"], len(own)))
    model.save_pretrained(dest / final)
    evaluate(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--counted", action="store_true")
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    main(args.counted, args.examples)

"""Can a fine-tuned Qwen3-8B write four voices better than the original?

tuned     the counting melody model from the rhythm study, trained on four-voice music
original  the untouched model, shown two training pieces in the same format
self      tuned, then one short pass over its own samples that score as musical

All sampling is unconstrained. Every sample is kept and scored as written.
"""

import hashlib
import json
import random
import time
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from christmasgpt.voices import score
from experiments.scale.train import REVISIONS, SEED, encode, forward, load_model

REPO = "Qwen/Qwen3-8B-Base"
DEST = Path("voices-output")
PROMPTS = [
    f"This is a {kind} for four voices in the key of {key} in {metre} time."
    for kind in ("Christmas carol", "hymn")
    for metre in ("4/4", "3/4")
    for key in ("C", "G", "F", "D")
]


@torch.inference_mode()
def sample(model, tok, draws, seed, context="", size=4):
    model.eval()
    tok.padding_side = "left"
    out = []
    for i in range(0, len(PROMPTS), size):
        chunk = PROMPTS[i : i + size]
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
            max_new_tokens=1800,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
        )[:, batch.input_ids.shape[1] :]
        for j, s in enumerate(ids):
            out.append(
                {
                    "prompt": chunk[j // draws],
                    "draw": j % draws,
                    "ended": bool((s == tok.eos_token_id).any()),
                    "text": tok.decode(s, skip_special_tokens=True),
                }
            )
        print("sampled", len(out), flush=True)
    return out


def main():
    start = time.monotonic()
    path = Path("runs/voices-input.json")
    source = json.loads(path.read_text())
    rows = source["rows"]
    DEST.mkdir(exist_ok=False)
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISIONS["8"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    data = {uid: encode(tok, r) for uid, r in rows.items()}
    print("longest", max(len(d[0]) for d in data.values()), flush=True)
    model = load_model(REPO, REVISIONS["8"], True)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    report = {
        "repo": REPO,
        "revision": REVISIONS["8"],
        "seed": SEED,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "lr": 1e-4,
        "samples": {},
        "training": {},
    }

    def save(label):
        report["elapsed"] = time.monotonic() - start
        report["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(label, round(report["elapsed"]), round(report["peak_gib"], 1), flush=True)

    def fit(name, ids):
        torch.manual_seed(SEED)
        ids = sorted(ids, key=lambda k: len(data[k][0]))
        groups = [ids[i : i + 8] for i in range(0, len(ids), 8)]
        random.Random(SEED).shuffle(groups)
        model.train()
        torch.cuda.empty_cache()
        optim = torch.optim.AdamW(params, lr=report["lr"], weight_decay=0.01)
        history = []
        for group in groups:
            optim.zero_grad(set_to_none=True)
            batch = [data[k] for k in group]
            limit = max(1, 3200 // max(len(s[0]) for s in batch))
            total = 0.0
            for j in range(0, len(batch), limit):
                part = batch[j : j + limit]
                loss = forward(model, part, tok.eos_token_id)[0].sum() / len(batch)
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            history.append({"ids": group, "loss": total})
            if len(history) % 16 == 0:
                print(name, len(history), len(groups), round(total, 3), flush=True)
        report["training"][name] = history
        save(name)

    def evaluate(name, context="", size=4):
        report["samples"][name] = sample(model, tok, 4, 1000, context, size)
        marks = [score(s["prompt"], s["text"], s["ended"]) for s in report["samples"][name]]
        counts = [sum(m[k] for m in marks) for k in ("valid", "musical")]
        save(f"{name}: {counts[0]} valid, {counts[1]} musical of {len(marks)}")

    status = set_peft_model_state_dict(model, load_file("runs/melody.safetensors"))
    if status.unexpected_keys or any("lora_" in k for k in status.missing_keys):
        raise ValueError("Adapter mismatch")
    fit("tuned", source["carol"] + source["hymn"] + source["bach"])
    model.save_pretrained(DEST / "tuned")
    evaluate("tuned")
    trained = [p.detach().clone() for p in params]

    with torch.no_grad():
        for p, p0 in zip(params, initial, strict=True):
            p.copy_(p0)
    shown = [
        min(
            (k for k in source["carol"] + source["hymn"] if f" {m} " in rows[k]["prompt"]),
            key=lambda k: len(data[k][0]),
        )
        for m in ("4/4", "3/4")
    ]
    report["shown"] = shown
    context = "".join(f"{rows[k]['prompt']}\nABC:\n{rows[k]['abc']}{tok.eos_token}" for k in shown)
    evaluate("original", context, size=2)

    if time.monotonic() - start > 6000:
        print("Skipping self-training to stay within the time limit", flush=True)
        return
    with torch.no_grad():
        for p, p0 in zip(params, trained, strict=True):
            p.copy_(p0)
    pool = sample(model, tok, 4, 5000) + sample(model, tok, 4, 6000)
    kept = {}
    for s in pool:
        if score(s["prompt"], s["text"], s["ended"])["musical"]:
            kept.setdefault(s["text"].strip(), s["prompt"])
    report["self"] = {"sampled": len(pool), "kept": len(kept)}
    save(f"self-training keeps {len(kept)}/{len(pool)}")
    if len(kept) < 16:
        return
    own = []
    for i, (abc, prompt) in enumerate(kept.items()):
        data[f"self-{i}"] = encode(tok, {"abc": abc, "prompt": prompt})
        own.append(f"self-{i}")
    real = random.Random(SEED).sample(source["carol"] + source["hymn"] + source["bach"], len(own))
    fit("self", own + real)
    model.save_pretrained(DEST / "self")
    evaluate("self")


if __name__ == "__main__":
    main()

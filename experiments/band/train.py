"""Can a fine-tuned Qwen3-8B write a whole band better than the original?

tuned     starts from an earlier adapter: the four-voice model for "band", the folk melody model
          for "songs"; then learns the band or song examples
original  the untouched model, shown two or three training pieces in the same format

With "songs" it uses the shorter pattern format of christmasgpt.song instead, without drum stage.
Both models get the same prompts, seeds and settings. Sampling is unconstrained and nothing is retried.
"""

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from christmasgpt.band import score_band
from christmasgpt.song import score_song
from experiments.scale.train import REVISIONS, SEED, encode, evaluate, forward, load_model

REPO = "Qwen/Qwen3-8B-Base"
SONGS = sys.argv[1:] == ["songs"]
NAME, SCORE, NEW_TOKENS = ("song", score_song, 1200) if SONGS else ("band", score_band, 2400)
DEST = Path(f"{NAME}-output")
PEAK, DRAWS = 2e-4, 4
KIND = "Christmas song" if SONGS else "Christmas carol for a band"
PROMPTS = [
    f"This is a {KIND} in the key of {key} in 4/4 time with a {style} beat."
    for style in (("pop", "march", "swing") if SONGS else ("rock", "soul", "funk", "latin"))
    for key in ("CGFDA" if SONGS else "CGFD")
]


@torch.inference_mode()
def sample(model, tok, context, size, seed=1000):
    model.eval()
    tok.padding_side = "left"
    for i in range(0, len(PROMPTS), size):
        chunk = PROMPTS[i : i + size]
        texts = [context + p + "\nABC:\n" for p in chunk]
        batch = tok(texts, padding=True, return_tensors="pt").to("cuda")
        torch.cuda.empty_cache()
        torch.manual_seed(seed + i)
        ids = model.generate(
            **batch,
            do_sample=True,
            temperature=1.0,
            top_p=0.9,
            top_k=0,
            num_return_sequences=DRAWS,
            max_new_tokens=NEW_TOKENS,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
        )[:, batch.input_ids.shape[1] :]
        yield [
            {
                "prompt": chunk[j // DRAWS],
                "draw": j % DRAWS,
                "ended": bool((s == tok.eos_token_id).any()),
                "text": tok.decode(s, skip_special_tokens=True),
            }
            for j, s in enumerate(ids)
        ]


def main():
    start = time.monotonic()
    path = Path(f"runs/{NAME}-input.json")
    source = json.loads(path.read_text())
    rows = source["rows"]
    DEST.mkdir(exist_ok=False)
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISIONS["8"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    data = {uid: encode(tok, r) for uid, r in rows.items()}
    model = load_model(REPO, REVISIONS["8"], True)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    status = set_peft_model_state_dict(model, load_file("runs/voices.safetensors"))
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
        "validation": {},
        "samples": {},
    }

    def save(label):
        report["elapsed"] = time.monotonic() - start
        report["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        (DEST / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(label, round(report["elapsed"]), round(report["peak_gib"], 1), flush=True)

    def validate(name):
        torch.cuda.empty_cache()
        scores = {}
        for k in source["validation"]:
            scores |= evaluate(model, data, [k], tok.eos_token_id)
        report["validation"][name] = scores
        means = {}
        for kind in ("band",) if SONGS else ("drums", "band"):
            found = [
                s["body"] for k, s in scores.items() if k.startswith("drums:") == (kind == "drums")
            ]
            means[kind] = round(sum(found) / len(found), 4)
        save(f"{name} validation {means}")
        return means["band"]

    def run(name, context="", size=4):
        found = report["samples"][name] = []
        for chunk in sample(model, tok, context, size):
            found += chunk
            save(f"{name} sampled {len(found)}")
        marks = [SCORE(s["prompt"], s["text"], s["ended"]) for s in found]
        counts = [sum(m[k] for m in marks) for k in ("valid", "musical")]
        save(f"{name}: {counts[0]} valid, {counts[1]} musical of {len(marks)}")

    schedule = []
    for i, ids in enumerate([*([] if SONGS else [source["drums"]]), *source["passes"]]):
        ids = sorted(ids, key=lambda k: len(data[k][0]))
        groups = [ids[j : j + 8] for j in range(0, len(ids), 8)]
        random.Random(SEED + i).shuffle(groups)
        schedule.append((f"stage {i}", groups))
    total, step = sum(len(g) for _, g in schedule), 0
    optim = torch.optim.AdamW(params, lr=PEAK, weight_decay=0.01)
    torch.manual_seed(SEED)
    validate("start")
    best = None
    for name, groups in schedule:
        model.train()
        torch.cuda.empty_cache()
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
            report["training"].append({"stage": name, "ids": group, "loss": value})
            if step % 16 == 0:
                print("step", step, total, round(value, 3), flush=True)
        loss = validate(name)
        model.save_pretrained(DEST / name.replace(" ", ""))
        # With few tunes, later passes may start to memorise: sample the best pass, not the last.
        if SONGS and (best is None or loss < best[0]):
            best = (loss, name, [p.detach().clone() for p in params])
    if best:
        report["sampled_stage"] = best[1]
        with torch.no_grad():
            for p, p0 in zip(params, best[2], strict=True):
                p.copy_(p0)
    run("tuned")

    with torch.no_grad():
        for p, p0 in zip(params, initial, strict=True):
            p.copy_(p0)
    carols = [k for k in source["passes"][0] if "Christmas" in rows[k]["prompt"]]
    shown = []
    for style in ("pop", "march", "swing") if SONGS else ("rock", "soul"):
        taken = {k.rsplit(":", 1)[0] for k in shown}
        options = [
            k
            for k in carols
            if f"a {style} beat" in rows[k]["prompt"] and k.rsplit(":", 1)[0] not in taken
        ]
        shown.append(min(options, key=lambda k: len(data[k][0])))
    report["shown"] = shown
    context = "".join(f"{rows[k]['prompt']}\nABC:\n{rows[k]['abc']}{tok.eos_token}" for k in shown)
    print("examples", len(tok.encode(context)), flush=True)
    run("original", context, size=3)


if __name__ == "__main__":
    main()

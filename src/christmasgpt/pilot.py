"""One fixed development fold, two matched last-block adaptations."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import transformers
from transformers import BartForConditionalGeneration, BartTokenizerFast

from christmasgpt.baseline import PROMPT

ROOT = Path("checkpoints/bart")
MANIFEST = Path("data/processed/manifest.jsonl")
CONFIG = {
    "seed": 42,
    "fold": 0,
    "batch": 4,
    "epochs": 3,
    "lr": 5e-5,
    "weight_decay": 0.01,
    "clip": 1.0,
}
PROMPTS = [
    PROMPT,
    "This is a traditional Christmas carol in C major in 4/4 time.",
    "This is a traditional Christmas carol in F major in 4/4 time.",
    "This is a traditional Christmas carol in D major in 6/8 time.",
]
DECODE = {
    "do_sample": True,
    "top_p": 0.9,
    "top_k": 0,
    "num_beams": 1,
    "no_repeat_ngram_size": 0,
    "max_new_tokens": 384,
    "early_stopping": False,
    "num_return_sequences": 2,
}


def split(rows, fold):
    eligible = [r for r in rows if r.get("abc") and isinstance(r["fold"], int)]
    carols = {r["family"]: r for r in eligible if r["category"] == "CHRISTMAS"}
    train = [r for r in carols.values() if r["fold"] != fold]
    val = [r for r in carols.values() if r["fold"] == fold]
    pool = [
        r
        for r in eligible
        if r["family"] not in carols
        and r["fold"] != fold
        and r["category"] not in {"ADVENT", "EPIPHANY"}
    ]
    controls = []
    for r in train:

        def cost(c, r=r):
            return (c["headers"]["M"] != r["headers"]["M"], abs(c["tokens"] - r["tokens"]), c["id"])

        chosen = min(pool, key=cost)
        controls.append(chosen)
        pool = [c for c in pool if c["family"] != chosen["family"]]
    if len({r["family"] for r in train + val + controls}) != len(train + val + controls):
        raise ValueError("Family collision")
    return {"christmas": train, "hymns": controls, "validation": val}


def prepare(tokenizer, fold=CONFIG["fold"]):
    rows = list(map(json.loads, MANIFEST.read_text().splitlines()))
    for r in rows:
        if not r.get("abc"):
            continue
        target = r["abc"].removeprefix("X:1\n").strip()
        h = r["headers"]
        r["prompt"] = f"This is a traditional melody in the key of {h['K']} in {h['M']} time."
        encoded = tokenizer(target, return_offsets_mapping=True)
        if (
            tokenizer.decode(encoded.input_ids, skip_special_tokens=True) != target
            or len(encoded.input_ids) > 1024
        ):
            raise ValueError(r["title"])
        r["tokens"] = len(encoded.input_ids)
        start = target.index("\n", target.index("K:")) + 1
        r["body"] = [end > start for _, end in encoded.offset_mapping]
        r["target"] = target
    return split(rows, fold)


def batches(rows):
    for i in range(0, len(rows), CONFIG["batch"]):
        yield rows[i : i + CONFIG["batch"]]


def forward(model, tok, rows):
    inputs = tok([r["prompt"] for r in rows], padding=True, return_tensors="pt")
    labels = tok([r["target"] for r in rows], padding=True, return_tensors="pt").input_ids
    labels[labels == tok.pad_token_id] = -100
    return model(**inputs, labels=labels, use_cache=False), labels


@torch.no_grad()
def evaluate(model, tok, rows):
    model.eval()
    totals = []
    for batch in batches(rows):
        out, labels = forward(model, tok, batch)
        losses = torch.nn.functional.cross_entropy(
            out.logits.transpose(1, 2), labels, reduction="none"
        )
        for r, loss in zip(batch, losses, strict=True):
            values = loss[: r["tokens"]]
            body = values[torch.tensor(r["body"])]
            totals.append(
                {"title": r["title"], "nll": values.mean().item(), "body": body.mean().item()}
            )
    return dict(
        per_song=totals, **{k: sum(t[k] for t in totals) / len(totals) for k in ("body", "nll")}
    )


def train(model, tok, rows, val):
    torch.manual_seed(CONFIG["seed"])
    rng = random.Random(CONFIG["seed"])
    params = list(model.model.decoder.layers[-1].parameters())
    model.model.decoder.layers[-1].requires_grad_(True)
    optim = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    history = []
    indices = list(range(len(rows)))
    for epoch in range(CONFIG["epochs"]):
        rng.shuffle(indices)
        model.train()
        losses = []
        for batch in batches([rows[i] for i in indices]):
            optim.zero_grad(set_to_none=True)
            out, _ = forward(model, tok, batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, CONFIG["clip"], error_if_nonfinite=True)
            optim.step()
            losses.append(out.loss.item())
        metrics = evaluate(model, tok, val)
        history.append({"epoch": epoch + 1, "steps": losses, "validation": metrics})
        print(epoch + 1, sum(losses) / len(losses), metrics["nll"], metrics["body"], flush=True)
    return history


@torch.inference_mode()
def generate(model, tok):
    model.eval()
    torch.manual_seed(CONFIG["seed"])
    inputs = tok(PROMPTS, padding=True, return_tensors="pt")
    ids = model.generate(**inputs, **DECODE)
    return ["X:1\n" + s for s in tok.batch_decode(ids, skip_special_tokens=True)]


def run(dest):
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG["seed"])
    tok = BartTokenizerFast.from_pretrained(ROOT)
    data = prepare(tok)

    def checksum(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    manifest = checksum(MANIFEST)
    if manifest != Path("results/corpus.sha256").read_text().split()[0]:
        raise ValueError("Manifest changed")
    report = {
        "config": CONFIG,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model": "sander-wood/text-to-music",
        "weights": checksum(ROOT / "pytorch_model.bin"),
        "manifest": manifest,
        "device": "cpu",
        "aws_usd": 0,
        "prompts": PROMPTS,
        "decode": DECODE,
        "split": {
            k: [
                {key: r[key] for key in ("id", "family", "title", "tokens", "prompt")} for r in rows
            ]
            for k, rows in data.items()
        },
        "arms": {},
    }
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("frozen", "christmas", "hymns"):
        model = BartForConditionalGeneration.from_pretrained(ROOT, local_files_only=True)
        model.requires_grad_(False)
        report["parameters"] = model.num_parameters()
        print(name, flush=True)
        start = time.perf_counter()
        if name == "frozen":
            history = [{"epoch": 0, "validation": evaluate(model, tok, data["validation"])}]
        else:
            history = train(model, tok, data[name], data["validation"])
            torch.save(model.model.decoder.layers[-1].state_dict(), dest / f"{name}.pt")
        arm = {
            "history": history,
            "trainable": model.num_parameters(only_trainable=True),
            "fit_eval_seconds": time.perf_counter() - start,
        }
        report["arms"][name] = arm
        arm["samples"] = generate(model, tok)
        (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    run(parser.parse_args().destination)

"""One Qwen size per process. Folds always restart from the same adapter."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from christmasgpt.grammar import Bars

REVISIONS = {
    "0.6": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    "1.7": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
    "4": "906bfd4b4dc7f14ee4320094d8b41684abff8539",
    "8": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
}
SEED = 42
HEADER = "X:1\nM:4/4\nL:1/4\nQ:1/4=100\nK:C\n"
PROMPT = "This is a traditional Christmas carol in C major in 4/4 time.\nABC:\n" + HEADER


def encode(tok, row):
    prefix = tok.encode(row["prompt"] + "\nABC:\n")
    text = row["abc"]
    start = text.index("\n", text.index("K:")) + 1
    target = tok(text, return_offsets_mapping=True)
    split = next(i for i, (_, end) in enumerate(target.offset_mapping) if end > start)
    return prefix + target.input_ids + [tok.eos_token_id], len(prefix), len(prefix) + split


def forward(model, batch, pad):
    width = max(len(ids) for ids, _, _ in batch)
    x = torch.tensor([ids + [pad] * (width - len(ids)) for ids, _, _ in batch], device="cuda")
    col = torch.arange(width, device="cuda")[None, :]
    end, first, body = torch.tensor([[len(ids), a, b] for ids, a, b in batch], device="cuda").T
    mask = col < end[:, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=x, attention_mask=mask.long(), use_cache=False).logits
        loss = F.cross_entropy(logits[:, :-1].transpose(1, 2), x[:, 1:], reduction="none")

    def mean(valid):
        valid = valid[:, 1:]
        return (loss * valid).sum(1) / valid.sum(1)

    return mean(mask & (col >= first[:, None])), mean(
        (col >= body[:, None]) & (col < end[:, None] - 1)
    )


@torch.no_grad()
def evaluate(model, data, ids, pad):
    model.eval()
    out = {}
    for i in range(0, len(ids), 4):
        keys = ids[i : i + 4]
        full, body = forward(model, [data[k] for k in keys], pad)
        for k, a, b in zip(keys, full.tolist(), body.tolist(), strict=True):
            out[k] = {"full": a, "body": b}
    return out


@torch.inference_mode()
def generate(model, tok):
    model.eval()
    inputs = tok(PROMPT, return_tensors="pt").to("cuda")
    n = inputs.input_ids.shape[1]
    result = {}
    for key, rule in [("free", None), ("bars", Bars(tok, n))]:
        torch.manual_seed(SEED)
        seq = model.generate(
            **inputs,
            prefix_allowed_tokens_fn=rule,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=0.9,
            max_new_tokens=192 if rule is None else 64,
            num_return_sequences=8,
            pad_token_id=tok.eos_token_id,
            use_cache=True,
        )
        result[key] = [
            HEADER
            + tok.decode(s[n:], skip_special_tokens=True).strip()
            + ("]" if rule else "")
            + "\n"
            for s in seq
        ]
    return result


def main(size, checkpoint=False):
    start = time.monotonic()
    torch.manual_seed(SEED)
    source = json.loads(Path("runs/scale-input.json").read_text())
    repo = f"Qwen/Qwen3-{size}B-Base"
    rev = REVISIONS[size]
    dest = Path("outputs") / size
    dest.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    data = {k: encode(tok, r) for k, r in source["rows"].items()}
    model = load_model(repo, rev, checkpoint)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    report = {
        "repo": repo,
        "revision": rev,
        "manifest": source["manifest"],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "trainable": sum(p.numel() for p in params),
        "seed": SEED,
        "gradient_checkpointing": checkpoint,
        "prompt": PROMPT,
        "folds": [],
        "samples": {},
    }
    print(repo, report["trainable"], flush=True)
    for i, split in enumerate(source["folds"]):
        with torch.no_grad():
            for p, p0 in zip(params, initial, strict=True):
                p.copy_(p0)
        val = split["validation"]
        ids = split["christmas"].copy()
        fold = {
            "index": i,
            "split": split,
            "base": evaluate(model, data, val, tok.eos_token_id),
            "losses": [],
        }
        if i == 0:
            report["samples"]["base"] = generate(model, tok)
        rng = random.Random(SEED)
        torch.manual_seed(SEED)
        optim = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
        model.train()
        for _ in range(3):
            rng.shuffle(ids)
            for batch in torch.tensor_split(torch.arange(len(ids)), 5):
                optim.zero_grad(set_to_none=True)
                loss = forward(model, [data[ids[j]] for j in batch.tolist()], tok.eos_token_id)[
                    0
                ].mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optim.step()
                fold["losses"].append(loss.item())
        fold["adapted"] = evaluate(model, data, val, tok.eos_token_id)
        if i == 0:
            model.save_pretrained(dest / "adapter")
            report["samples"]["adapted"] = generate(model, tok)
        report["folds"].append(fold)
        report["seconds"] = time.monotonic() - start
        report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(size, i, report["seconds"], report["peak_allocated_gib"], flush=True)


def load_model(repo, rev, checkpoint):
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=rev,
        quantization_config=quant,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=checkpoint)
    torch.manual_seed(SEED)
    model = get_peft_model(
        base,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=REVISIONS)
    parser.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    main(args.size, args.checkpoint)

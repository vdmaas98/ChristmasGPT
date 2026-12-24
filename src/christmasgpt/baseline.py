"""Replay the December pilot on CPU and preserve each uncorrected sample."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from music21 import converter, stream

PROMPT = (
    "This is a gentle traditional English Christmas carol in G major "
    "in 3/4 time, sung on a snowy winter night."
)


def repair(text: str) -> str:
    text = re.sub(r"(?m)^L1/", "L:1/", text)
    return re.sub(r"(?m)^M:3/4=\d+$", "M:3/4", text)


def measure(text: str) -> dict:
    try:
        score = converter.parse(text, format="abc")
        notes = len(score.flatten().notes)
        bars = [
            float(m.duration.quarterLength)
            for m in score.recurse().getElementsByClass(stream.Measure)
        ]
        return {"parsed": True, "notes": notes, "bar_quarters": bars}
    except Exception as error:  # noqa: BLE001 - record parser failures per sample
        return {"parsed": False, "error": str(error)}


def main():
    import torch
    import transformers
    from transformers import BartConfig, BartForConditionalGeneration, BartTokenizerFast

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    root = Path("checkpoints/bart")
    weights = root / "pytorch_model.bin"
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    # Construct before loading to preserve the pilot's random number sequence.
    model = BartForConditionalGeneration(BartConfig.from_pretrained(root))
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    model.eval()
    tokenizer = BartTokenizerFast.from_pretrained(root)
    inputs = tokenizer(args.prompt, return_tensors="pt").input_ids
    settings = {
        "do_sample": True,
        "top_p": 0.9,
        "top_k": 0,
        "num_beams": 1,
        "num_return_sequences": 4,
        "max_new_tokens": 384,
        "early_stopping": False,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    samples = []
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(2):
            for seq in model.generate(inputs, **settings):
                samples.append("X:1\n" + tokenizer.decode(seq, skip_special_tokens=True))
    report = {
        "seconds": time.perf_counter() - start,
        "prompt": args.prompt,
        "seed": args.seed,
        "model": "sander-wood/text-to-music",
        "weights_sha256": digest,
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "generation": settings,
        "samples": [],
    }
    for i, text in enumerate(samples):
        name = f"{i}.abc"
        (args.output / name).write_text(text)
        fixed = repair(text)
        row = {
            "file": name,
            "changed": fixed != text,
            "raw": measure(text),
            "repaired": measure(fixed),
        }
        report["samples"].append(row)
        print(name, row["raw"]["parsed"], row["repaired"]["parsed"], row["repaired"].get("notes"))
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

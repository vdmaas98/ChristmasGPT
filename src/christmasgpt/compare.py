"""Generate paired free and metrical continuations from the adapted BART checkpoint."""

import json
from pathlib import Path

import torch
from transformers import BartForConditionalGeneration, BartTokenizerFast

from christmasgpt.grammar import Bars
from christmasgpt.pilot import PROMPTS, ROOT

HEADER = "X:1\nM:4/4\nL:1/4\nQ:1/4=100\nK:C\n"


def main():
    torch.set_num_threads(4)
    model = BartForConditionalGeneration.from_pretrained(ROOT)
    model.model.decoder.layers[-1].load_state_dict(
        torch.load("runs/pilot/christmas.pt", weights_only=True)
    )
    model.eval()
    tok = BartTokenizerFast.from_pretrained(ROOT)
    prefix = torch.tensor(
        [
            [
                model.config.decoder_start_token_id,
                tok.bos_token_id,
                *tok.encode(HEADER[4:], add_special_tokens=False),
            ]
        ]
    )
    inputs = tok(PROMPTS[1], return_tensors="pt")
    samples = {}
    for name, constraint in [("free", None), ("bars", Bars(tok, prefix.shape[1]))]:
        torch.manual_seed(42)
        ids = model.generate(
            **inputs,
            decoder_input_ids=prefix,
            prefix_allowed_tokens_fn=constraint,
            num_beams=1,
            no_repeat_ngram_size=0,
            early_stopping=False,
            do_sample=True,
            top_p=0.9,
            top_k=0,
            num_return_sequences=3,
            max_new_tokens=192,
        )
        samples[name] = [
            HEADER
            + tok.decode(x[prefix.shape[1] :], skip_special_tokens=True).strip()
            + ("]" if constraint else "")
            + "\n"
            for x in ids
        ]
    Path("results/bart-bars.json").write_text(json.dumps(samples, indent=2) + "\n")


if __name__ == "__main__":
    main()

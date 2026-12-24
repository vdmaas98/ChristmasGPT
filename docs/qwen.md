# Can a small general model write a carol?

[Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) ran locally in FP32 with PEFT on four CPU threads. The smaller model made it possible to test the method before paying for GPU time. This was standard LoRA without quantisation or Unsloth.

## Reproduction

Run from the root after the corpus and BART pilot (the comparison loads runs/pilot/christmas.pt). The training command expects a fresh runs/qwen directory. The report files in results are regenerated.

```sh
sh scripts/qwen.sh
uv sync --locked --project experiments/qwen
PYTHONPATH=src experiments/qwen/.venv/bin/python experiments/qwen/train.py
PYTHONPATH=src experiments/qwen/.venv/bin/python experiments/qwen/replay.py
uv run --locked python -m christmasgpt.compare
uv run --locked python -m christmasgpt.arrange
```

[Training history and samples](../results/qwen.json) · [BART samples](../results/bart-bars.json) · [Per-sample audit](../results/arrangements.json)

## Update and loss

For each query and value projection in the last four layers, the forward pass adds (16/8) B A x to the frozen W x, with dropout 0.05 on the adapter input during training. A projects to eight coordinates and B maps back to the output dimension. A projection thus trains 8 times the sum of input and output widths. Queries change where attention goes and values change the information retrieved. Restricting the update to upper layers reduces backward computation. This choice is a starting point, not an optimality claim.

The adapter trains 163,840 of 596,213,760 parameters including the adapter. The prompt is visible to attention but its labels are masked with -100. Next-token loss covers ABC including the header and EOS. AdamW at 0.0002 with four accumulated single-song gradients and clipping at 1 gives five updates per epoch. Validation NLL averaged equally over six held-out families went from 2.437 to 2.393, 2.322 and 2.231 over three epochs. Training plus evaluation took around 29 seconds. One seed, one development fold and 20 training families. Different tokenisers and target formats preclude comparing these losses numerically to BART.

## What the constraint contributes

We supply C major, 4/4, quarter-note units and tempo 100. Free continuation caps are 192 tokens for BART and 128 for Qwen. These caps can truncate tunes. Three samples per condition use seed 42, nucleus 0.9 and no top-k cutoff. Free continuations passed the bar check in 1/3 cases for adapted BART and 0/3 each for Qwen before and after adaptation. Music21 can substitute pitches for bad input.

The decoder masks illegal tokens before sampling. It permits ten diatonic pitches, lengths one through four and a mandatory separator when the budget reaches zero. The wrapper closes the final bar after eight measures. All nine constrained tunes passed and exported. This narrow grammar excludes pickups, shorter notes, rests and accidentals. It supplies structure by construction. The separate loop variant forces a different starting pitch after two identical bars. The worst LoRA sample went from one unique bar to two, still highly repetitive.

For the nine constrained tunes, the longest exact match across 278 scores was six transitions using semitone differences paired with consecutive duration ratios. This ignores rests and absolute tempo. It cannot certify originality. The loop variant reached seven. The separate nearest-melody ratio compares pitch intervals only.

The stereo examples add algorithmic bass, sustained harmony and arpeggiated bells. Chords maximise duration-weighted coverage of melody pitches with a downbeat bonus among C, Dm, F, G and Am. The melody plays one octave higher. Compare against the solo WAV and melody MIDI before judging the generated music. Examples are selected for listening, not a blinded quality test.

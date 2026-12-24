# Scaling Qwen3 for symbolic music

**Question.** Does a larger base model predict unseen carol melodies more accurately after the same 15 updates? Does that translate into better free generation? These are different tasks. A low loss on a correct prefix can coexist with looping when a model feeds its own predictions back.

## Study design

- Four pinned Qwen3 base checkpoints (0.6B, 1.7B, 4B and 8B), with each quantised base serving as its own control. The earlier CPU pilot used a different adapter and is excluded.
- Reuse the BART study's five melody-family folds. Each of 26 tunes is evaluated once per size before and after fine-tuning. The fifth of the data held out varies with fold. No augmented examples. The folds are development data and pretraining contamination remains possible.
- Use the same neutral key and metre conditioning as the pilot. Train on ABC and EOS with equal song weighting. For the primary metric exclude the prompt, ABC header, padding and EOS. Shift logits by one position for causal prediction. Measure mean negative log likelihood in nats per body token for each tune, then average tunes equally. A token crossing the key-line boundary counts as body. The statistic still captures notation conventions.
- Each epoch randomly partitions 20 or 21 songs into five batches. AdamW uses a fixed learning rate of 0.0001, weight decay 0.01 and gradient norm clipping at 1. Restore the initial adapter and reset the optimiser and random seeds before each fold. Use epoch three throughout. No checkpoint selection on validation loss.
- Resample the 26 paired family differences 10,000 times with replacement, reporting the 2.5th and 97.5th percentiles. This describes sensitivity to which tunes are included. Shared training sets make observations dependent. It cannot quantify training-seed variance or establish a significant size effect.
- For generation use only fold zero, a fixed Christmas prompt in C major and a supplied ABC header. Each size yields eight samples per condition, before and after adaptation, both free (192 new tokens maximum) and constrained (eight bars, restricted alphabet). Use seed 42, temperature 1 and top-p 0.9. Count free samples with at least eight parsed notes and full 4/4 bars allowing complementary pickups. The cap can truncate valid phrases. A parser can tolerate broken notation. The constrained grammar guarantees length and meter, so measure diversity and overlap separately.

## Why QLoRA fits

Linear projections in the backbone are stored as 4-bit NF4 with double quantisation of scales. Computation uses BF16 with some operations and trainable weights in higher precision. A frozen quantised matrix still transmits gradients to earlier layers via its input. For input x the adapter adds **2 B A x** to the base projection during inference. A maps to 16 dimensions and B maps back. Both are trained. The multiplier is alpha divided by rank, here 32 / 16. Dropout on the adapter input is 0.05 during training.

We adapt query and value projections in every transformer block. The number of trainable weights therefore grows with the model's dimensions. This is a fixed-recipe comparison with different parameter and compute budgets. Device memory also includes activations, the vocabulary projection, non-quantised tensors and optimiser state. Peak allocation is the PyTorch high-water mark, not total device consumption.

## Reproduce

From a checkout with the main environment and Open Hymnal corpus built, create the 26-song transfer file locally.

```sh
uv run --locked python experiments/scale/prepare.py
```

On an isolated Linux CUDA machine with uv, run from a fresh project directory containing experiments/scale, src/christmasgpt and runs/scale-input.json. The script creates .venv, downloads the pinned checkpoints sequentially and removes each temporary model cache after success. Reserve a fresh directory for this experiment. No credentials or drone project files are required.

```sh
bash experiments/scale/run.sh
```

Bring outputs back as runs/scale. The fold-zero adapters remain local. For the analysis, fetch the seasonal reference collection as described in [dataset notes](dataset.md).

```sh
mkdir -p results/scale
for size in 0.6 1.7 4 8; do
    cp "runs/scale/$size/report.json" "results/scale/$size.json"
done
uv run --locked python -m christmasgpt.scaling
uv run --locked python experiments/scale/report.py
```

Open [the listening report](listen.html) in a browser. It works offline and synthesises the 64 constrained examples directly from pitch and duration events. The JSON reports also retain the free outputs, including failures.

## Memory incident

The first 8B run completed fold zero at 17.91 GiB peak allocation. The second fold has 21 training families and a five-example batch. Backpropagation ran out of device memory at 21.04 GiB allocated when requesting another 714 MiB. We restarted all five 8B folds from the pinned base using gradient checkpointing. This recomputes activations during backward instead of retaining every layer's intermediates. It preserves examples and optimiser steps while increasing compute. The smaller runs did not use checkpointing. The successful 8B retry used already downloaded weights, so elapsed times are not comparable throughput measurements.

## Regenerating portfolio assets

After analysis, run the following in the main environment. The preview command requires FFmpeg and always takes draw 1 for both 8B checkpoints.

```sh
uv run --locked python experiments/scale/figure.py
uv run --locked python experiments/scale/preview.py
```

The same constrained prompt and timbre are used for both MP3s. The browser report uses a different, lightweight Web Audio synthesiser for all its samples.

## Results

| Qwen3 | Trainable weights | Peak GiB | Frozen loss | Adapted loss | Paired reduction (95% bootstrap range) | Mean distinct bars after adaptation |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B | 2,293,760 | 5.47 | 2.539 | 2.056 | 0.483 (0.422–0.542) | 5.00 |
| 1.7B | 3,211,264 | 8.47 | 2.277 | 1.948 | 0.329 (0.290–0.368) | 6.75 |
| 4B | 5,898,240 | 14.36 | 2.051 | 1.668 | 0.383 (0.324–0.438) | 6.88 |
| 8B | 7,667,712 | 11.71 | 1.864 | 1.542 | 0.323 (0.277–0.367) | 5.50 |

Every family improved within each size. The larger model's advantage was already visible before adaptation. The largest relative reduction occurred at 0.6B (19.0%). The 4B samples contained more distinct bars than the 8B samples on this prompt. More distinct bars can also mean less thematic repetition.

Only one free continuation passed the duration check and it ended on a note without a final barline. None passed both checks. For constrained draws, the longest exact interval and duration-ratio matches reached six transitions against the fold-zero training set, six against Hardy and four against the contemporary parts. These short excerpts and a single prompt cannot settle questions about style or copying.

[Raw 0.6B](../results/scale/0.6.json) · [1.7B](../results/scale/1.7.json) · [4B](../results/scale/4.json) · [8B](../results/scale/8.json) · [GPU environment](../results/scale/environment.txt)

The EC2 run lasted about 16½ minutes from launch to stop request, including setup and the failed attempt. Estimated compute cost is $0.33 using the project's assumed $1.212 per hour, excluding ongoing storage and other charges. This is not a billing record.

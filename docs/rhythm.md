# Can Qwen keep time without a grammar?

**Question.** After the [folk study](folk.md) Qwen3-8B wrote a complete, regular tune in 1 of 16 strict attempts. Can training data alone fix that, with no constraint on the output?

## Findings

Each model wrote 128 tunes from the same 32 prompts, half of them asking for a Christmas carol.

| Model | Strict pass | 95% interval | Passes and is varied |
|---|---:|---:|---:|
| Original Qwen, description only | 0 (0%) | 0–3% | 0 (0%) |
| Original Qwen, three example songs | 8 (6%) | 3–12% | 3 (2%) |
| Original Qwen, three counted example songs | 2 (2%) | 0–6% | 0 (0%) |
| Previous folk → hymns → carols model | 13 (10%) | 6–17% | 8 (6%) |
| Its folk stage alone | 16 (13%) | 8–19% | 13 (10%) |
| Clean notation | 41 (32%) | 25–41% | 32 (25%) |
| Clean notation + self-training | 45 (35%) | 27–44% | 37 (29%) |
| Counted notation | 77 (60%) | 51–68% | 43 (34%) |
| **Counted notation + self-training** | **93 (73%)** | 64–80% | **72 (56%)** |

*Strict pass* means the model wrote its own headers, followed the requested key and metre, stopped by itself and produced only regular bars. The scorer is unchanged from the folk study. *Varied* means at least eight bars, half of them different. That column was added after the first counted result, because 34 of its 77 passes were short or looping.

**Notation mattered.** The previous model saw several ways of writing the same rhythm. One whole-number notation tripled the pass rate.

**Counting mattered more for rhythm than for variety.** Stating the beat position after each note raised passes from 32% to 60%, but varied passes only from 25% to 34%, which chance could explain.

**Self-training helped once counting worked.** It added little to the clean model. For the counted model it raised varied passes from 34% to 56%.

**The notation alone does not do it.** Shown the same three songs with counting marks, the original model passed 2 of 128, and both copied more than half of a training tune. It rarely stops cleanly. Judging only its first closed tune and ignoring anything after it would give 10 of 128.

**An early theory failed.** The hymn and carol stages were suspected of undoing the folk rhythm. The folk stage alone did about equally badly.

**Remaining errors.** Of the final model's 35 failures, 28 have only a wrong first or last bar. It writes down where the tune must end and then misses it. Results by metre range from 28/32 in 4/4 to 17/32 in 6/8. Christmas prompts pass 45/64 against 48/64 for the others.

**Copying.** No passing tune from the final model shares more than half its length in one exact interval-and-rhythm run with a tune in the original training set. Shorter borrowed phrases are possible.

## Listen

The first varied Christmas pass in each metre, unedited and without accompaniment: [4/4](../examples/rhythm/carol-4-4.mp3) · [3/4](../examples/rhythm/carol-3-4.mp3) · [2/4](../examples/rhythm/carol-2-4.mp3) · [6/8](../examples/rhythm/carol-6-8.mp3). ABC and MIDI files sit alongside.

Correct rhythm is not the same as a good tune, and nobody has rated these for quality or Christmas character.

## Design

**Clean notation.** Every tune uses L:1/16, so each note has a whole-number length and a 4/4 bar totals 16. Slurs and tempo lines are removed. Each conversion was compared with the original pitches and durations. This kept 2,040 folk tunes, 76 hymns and 16 carols from fold zero.

**Counted notation.** The same tunes, plus the position in the bar after each note and the start and end positions of the tune.

```
N:start 12 end 12
G4@16 | G4@4 G4@8 A4@12 G4@16 | ... | G4@4 z8@12 |]
```

Only the counting marks are removed before scoring. Lengths and barlines stay as written, so a miscounted bar still fails.

**Training.** Fresh adapters with the earlier QLoRA settings. One pass over the folk tunes, then one mixed pass of hymns, carols three times and an equal number of folk tunes for rehearsal. Both notations use the same tunes in the same order.

**Self-training.** Each model writes 256 more tunes with other seeds. Those that pass a fast rhythm check and the variety rule are mixed with folk tunes and carols for one short pass. The clean model kept 68 and the counted model 108. The variety rule is therefore also a training filter for these two arms.

**Limits.** One training seed. Prompts repeat four times each, so the intervals treat related samples as independent. The counted arms had a higher length limit (900 against 640 tokens). Fourteen of the counted model's samples had not stopped by then, against one after self-training. The clean and counted models differ from the previous one in several ways at once, including the mixed second stage. Prediction loss was not measured because it is not comparable across notations.

**Resources.** About 82 minutes for the first run and 71 for the counted run on one A10G, roughly $3.10 at the assumed $1.212/hour. Two failed starts added about $0.10. Storage and other charges are excluded.

## Reproduction

```sh
uv run --locked python experiments/rhythm/prepare.py
```

On the GPU host, supply src/christmasgpt, the scale and rhythm experiment directories and runs/rhythm-input.json. The first run also needs the folk study's adapters as runs/previous.safetensors and runs/folk.safetensors. Use a fresh directory for each run.

```sh
bash experiments/rhythm/gpu.sh
bash experiments/rhythm/gpu.sh --counted
bash experiments/rhythm/gpu.sh --examples
```

Copy the reports to results/rhythm/report.json, results/rhythm/counted.json and results/rhythm/examples.json, then run

```sh
uv run --locked python -m christmasgpt.keeptime
PYTHONPATH=. uv run --locked python experiments/rhythm/listen.py
```

[First report](../results/rhythm/report.json) · [Counted report](../results/rhythm/counted.json) · [Original model with counted examples](../results/rhythm/examples.json) · [Analysis](../results/rhythm/analysis.json) · [Training code](../experiments/rhythm/train.py)

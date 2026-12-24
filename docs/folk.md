# Does a larger folk corpus help Qwen finish a tune?

**Question.** The [hymn-first recipe](transfer.md) predicted carols well but never wrote a regular, closed tune freely. Does one pass over 2,048 folk melodies before the hymns and carols change that?

## Findings

| Recipe | Updates | Mean held-out melody NLL |
|---|---:|---:|
| Hymns (previous study) | 25 | 1.453 |
| Hymns → carols (previous study, control) | 40 | 1.417 |
| Folk | 256 | 1.641 |
| Folk → hymns | 281 | **1.294** |
| Folk → hymns → carols | 296 | 1.309 |

**Prediction improved.** Adding the folk stage to the full recipe reduced loss by 0.108 nats per token (7.6%), with a paired bootstrap range of 0.076 to 0.146. It won on 25 of 26 carols and in all five folds. The exception, *Of The Father's Love Begotten*, was a near tie (−0.001).

**The carol stage no longer helped.** After folk and hymns, the final 15 carol updates raised mean loss by 0.016. The range (−0.012 to 0.045) includes zero, and 11 of 26 carols improved. The recipe with the lowest loss never trained on a carol. It was not chosen in advance as the primary comparison.

**Free generation improved but remains unreliable.**

| Free-generation check | Control | With folk stage |
|---|---:|---:|
| Strict: writes its own headers, follows the prompt, stops, regular bars | 0/16 | 1/16 |
| Earlier benchmark: headers supplied, regular and closed | 0/8 | 3/8 |
| Post hoc: mean share of full bars, slurs ignored | 40% | 71% |

The strict difference is one sample and is not evidence on its own. The post hoc row was added after seeing the output, because the strict reader rejects slurs, which are legal ABC. Ignoring them did not change either pass count. The share covers the 14 of 16 samples per model that could be read.

![Per-melody difference in prediction loss](folk.svg)

## Was it the folk music or just more training?

A matched control replaced the folk stage with 256 updates on the 100 hymns, repeated 20 or 21 times each. Both recipes then finished with identical hymn and carol stages, for 296 updates in total. This comparison was fixed before the run.

| Recipe, 296 updates | Mean held-out melody NLL |
|---|---:|
| Repeated hymns → hymns → carols | 1.376 |
| Folk → hymns → carols | **1.309** |

The folk recipe won by 0.067 nats per token (bootstrap range 0.026 to 0.109) and on 17 of 26 carols. The control still beat the 40-update recipe (1.417), so extra training explains part of the original gain.

**Repetition overfits quickly.** Loss on the held-out carols during the control's long stage was 1.340 after 64 updates, 1.754 after 128, 2.718 after 192 and 3.530 after 256. Stopping hymns at 64 updates would therefore have closed most of the gap. That stopping point was found afterwards on the same carols, so 1.340 flatters the control. The varied folk set allowed long training without this collapse.

The control passed 0 of 16 strict samples and 1 of 8 on the earlier benchmark. Updates and tunes per update match, but folk used 369,737 first-stage target tokens against 272,929.

[Control report](../results/folk/control.json) · [Matched analysis](../results/folk/matched.json)

## Listen

[The strict pass](../examples/folk/free.mp3) · [MIDI](../examples/folk/free.mid) · [ABC](../examples/folk/free.abc)

The model wrote all 28 bars, the headers and the ending. Nothing was repaired or arranged. It was selected because it is the only pass. The longest exact interval-and-rhythm match with any training tune is 6 of its 93 transitions. That does not establish originality. The prompt asked for a traditional melody, not a Christmas one.

## Limits

- **The headline 7.6% is not a matched-compute comparison.** Use the matched control above to judge the folk music itself. It separates variety from repetition, not folk style from any other varied corpus.
- **The strict prompt favours the folk recipe.** Its wording matches the folk training prompts.
- **One training seed.** Generation uses the fold-zero adapters only. The same 26 carols have informed several experiments.
- **The base model's training data is unknown.** It may include these folk songs or carols.

## Design

**Data.** The Essen folk-song files bundled with music21 9.7.1 hold 8,514 entries. The importer keeps simple monophonic tunes in 2/4, 3/4, 4/4 or 6/8 with regular bars. It drops seasonal titles, tunes sharing a ten-interval fragment with the hymnal or an accepted folk tune, and tunes similar to a carol. Of 2,101 accepted tunes, 2,048 were used. [Counts and file hashes](../results/folk/corpus.json) are published. The [licence note](https://raw.githubusercontent.com/cuthbertLab/music21/v9.7.1/music21/corpus/essenFolksong/license.txt) describes non-commercial use and uncertain underlying rights, so scores and adapters stay out of Git.

**Training.** Qwen3-8B-Base with the same revision, QLoRA settings, learning rate and seed as before. The folk stage is one pass in batches of eight. The 25 hymn and 15 carol updates use the same examples in the same order as the control.

**Generation.** Both models get the same four prompts and two sampling seeds, with two draws each. The control is the saved adapter from the previous study. Its restored fold-zero losses matched the original exactly. The strict scorer never repairs a sample.

**Resources.** The GPU script's training and evaluation took 1,129 seconds including model download, with a 12.5 GiB peak PyTorch allocation. The instance ran about 19½ minutes from start to stop request, roughly $0.40 at the assumed $1.212/hour, excluding storage and other charges.

## Reproduction

Build the corpus and transfer inputs as in the [previous study](transfer.md), then run

```sh
uv run --locked python experiments/folk/prepare.py
```

In a fresh CUDA workspace, supply src/christmasgpt, the scale, transfer and folk experiment directories and runs/folk-input.json. Place the previous study's transfer adapter at runs/previous.safetensors.

```sh
bash experiments/folk/gpu.sh
```

Copy folk-output back as runs/folk, then run

```sh
cp runs/folk/report.json results/folk/report.json
uv run --locked python -m christmasgpt.folk
uv run --locked python experiments/folk/figure.py
PYTHONPATH=. uv run --locked python experiments/folk/listen.py
```

The matched control needs the same inputs without the previous adapter. Run bash experiments/folk/control.sh, copy control-output/report.json to results/folk/control.json, then run christmasgpt.matched.

[Complete report](../results/folk/report.json) · [Analysis](../results/folk/analysis.json) · [Training code](../experiments/folk/train.py)

# Does learning other hymns help Qwen write a carol?

**Primary comparison.** Give an 8B model a budget of 40 updates. Should the first 25 expose it to 100 different hymns or repeat the small Christmas training set? Both routes end with the same three epochs of carols. The question concerns the usefulness of diverse examples at a fixed update count. The broader stage is supervised adaptation on symbolic music, not pretraining a new model from scratch.

## Findings

| Recipe | Mean held-out melody NLL | Distinct bars per constrained tune | Regular and closed free samples |
|---|---:|---:|---:|
| Frozen | 1.864 | 4.25 | 0/8 |
| 15 carol updates | 1.542 | 5.50 | 0/8 |
| 25 hymn updates | 1.453 | Not sampled | Not sampled |
| 40 carol updates | 1.559 | 5.75 | 0/8 |
| 25 hymn + 15 carol updates | **1.417** | **6.38** | 0/8 |

The mean paired improvement over the 40-step repetition control was **0.141 nats per token** (9.1%). The paired bootstrap range was 0.107 to 0.177. All five folds favoured the hymn-first schedule. Among individual melodies the largest improvement came on *O Come, All Ye Faithful* (+0.302). *Let Our Gladness Have No End* was the exception (−0.081).

![Per-melody difference in prediction loss](transfer.svg)

The hymn stage alone beat the earlier 15-step carol pilot. Adding the 15 Christmas updates to the hymn model reduced mean loss by a further 0.036 nats, improving 22 of 26 predictions. This comparison also adds steps. It cannot isolate Christmas style. The main 40-step contrast tests a training recipe that changes both example diversity and source genre.

Free generation remains the limiting factor. Across the constrained transfer samples the longest exact interval-and-duration match reached four transitions against the 20 training carols and six against the 100 hymns. The repeated-carol control reached four and five respectively. The hymn comparison for the control uses external references. The samples are insufficient to claim general originality.

**Resources.** First-stage targets totalled 13,309 tokens for hymns versus 12,920–13,837 for repeated carols across folds. Peak PyTorch allocation was 11.76 GiB. The GPU script took 626 seconds including model download. About 11 minutes 14 seconds elapsed between instance start and the stop request, for an estimated $0.23 at the assumed $1.212/hour, excluding persistent storage and other charges.

[Complete report](../results/transfer/report.json) · [Per-tune metrics and overlap analysis](../results/transfer/analysis.json) · [Adapter training](../experiments/transfer/train.py)

## Listen

The [repetition control](../examples/transfer/repeat.mp3) and [hymn-first version](../examples/transfer/transfer.mp3) are both draw one. The blind test below includes every constrained draw.

[**Lanterns on the Amstel**](../examples/transfer/lanterns.mp3) is a separate, curated example. I used all eight bars of transfer draw six, inserted the first four bars of draw five as a bridge, then reprised bars five through eight of draw six. I chose the chords and voicings, added the accompaniment and slowed the final two bars. The [ABC](../examples/transfer/lanterns.abc) contains the assembled melody and the [MIDI](../examples/transfer/lanterns.mid) contains four parts. The showcase is excluded from all metrics.

## Design

| Condition | First stage | Second stage | Updates |
|---|---|---|---:|
| Frozen | None | None | 0 |
| Short | None | Fold-specific carols | 15 |
| Hymns only | 100 non-seasonal hymns | None | 25 |
| Repeat | 100 presentations of training carols | Fold-specific carols | 40 |
| Transfer | 100 non-seasonal hymns | Fold-specific carols | 40 |

The first two conditions come from the [previous 8B experiment](scaling.md). The last two are the controlled comparison. The hymns-only result measures the model before Christmas exposure in this experiment.

**Split and provenance.** Take one accepted setting per family from the [Open Hymnal pipeline](dataset.md). Exclude all families represented among accepted Christmas, Advent or Epiphany scores, and any candidate with a contiguous ten-interval match to an accepted Christmas score. Cap candidate ABC length at 400 characters to limit padded batches. Choose 100 families without replacement using seed 42. The transfer set is disjoint from all 26 Christmas families, so its checkpoint is trained once and shared across folds. No Christmas validation family appears in the repeat condition for its own fold. The modern MIDI and Hardy collections remain external references. The title and interval heuristic may miss some relationships, and the base model's original training set is unknown.

**Training.** Qwen3-8B-Base at the same revision and 4-bit NF4 QLoRA configuration as the scale study. Each loss is averaged over target tokens within a song, then across songs. In stage one the repeat arm cycles through successive seeded shuffles of the 20 or 21 training tunes in groups of four. Each stage starts with a fresh AdamW optimiser and the same RNG seed. Both final stages carry forward their respective learned adapter weights. The last 15 batches contain exactly the same examples in the same order across both arms. Equal numbers of updates and examples do not imply equal token counts or compute. There are 300 actual updates across all folds because the first 25 hymn steps are shared.

**Evaluation.** Compare per-family body NLL (negative log likelihood, excluding prompt, ABC header, padding and EOS). The primary contrast is repeat minus transfer, so a positive value favours transfer. Pair by tune and resample 26 differences 10,000 times for a descriptive percentile interval. The folds share training examples and there is only one seed. Treat the interval as sensitivity to the selection of melodies. These development folds have informed multiple experiments.

**Generation.** On fold zero only, draw eight free continuations and eight constrained melodies per arm using the [same header, sampling settings and grammar](scaling.md). The grammar supplies metre and length. Count free samples with regular bars and an explicit terminal separator. Inspect the longest exact match of contiguous (semitone interval, duration ratio) pairs among the 20 training carols and the 100 non-seasonal hymns separately. Matching ignores rests and absolute tempo. A long fragment is a reason to inspect a tune, not proof of memorisation.

## Listening study

Download [the offline test](carol-test.html) and open it in a browser. It includes all 16 constrained clips from the two 40-step arms. Each participant hears the same draw indices paired, in random order, with transfer first in four of eight pairs. The browser hides condition labels until export. Both sides use the same synthesiser at 100 BPM, without accompaniment. The familiar tunes and the examples in the README can bias listeners, so present the test before the results.

Ask each listener to export one completed file. The page has no server and does not transmit responses. Store files in an ignored directory. Summarise the paired rating differences within each listener before averaging listeners, with positive values favouring transfer.

```sh
uv run --locked python -m christmasgpt.ratings runs/ratings/*.json
```

These are descriptive ratings on a five-point scale. No listener data is included. The two questions cover perceived Christmas character and willingness to replay.

## Reproduction

Run the earlier corpus and seasonal builds, then prepare the inputs on the local machine.

```sh
uv run --locked python experiments/scale/prepare.py
uv run --locked python experiments/transfer/prepare.py
```

In a fresh CUDA workspace with the [GPU dependencies](../results/scale/environment.txt) installed and activated, include the two experiment directories, src/christmasgpt and runs/transfer-input.json. The script checks for at least 18,000,000 KiB free, uses a fresh .hf cache, and clears that cache after a successful run. This study uses gradient checkpointing throughout.

```sh
bash experiments/transfer/gpu.sh
```

Copy transfer-output back as runs/transfer. It includes three local adapters (hymns, transfer and repeat), the latter two from fold zero. The report contains all folds, step-level losses and sample IDs. For local analysis and rendering with FFmpeg run

```sh
cp runs/transfer/report.json results/transfer/report.json
uv run --locked python -m christmasgpt.transfer
uv run --locked python experiments/transfer/listen.py
uv run --locked python experiments/transfer/showcase.py
uv run --locked python experiments/transfer/figure.py
```

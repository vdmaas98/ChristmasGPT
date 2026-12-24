# Can Qwen write four voices itself?

**Question.** Earlier pieces sounded good only after code added an accompaniment. Here the model writes soprano, alto, tenor and bass, and code only plays the notes. Does fine-tuning beat the original model?

## Findings

| 64 pieces per model | Valid | Musical |
|---|---:|---:|
| Original Qwen3-8B, shown two example pieces | 1 (2%) | 0 |
| First fine-tune, one voice after another | 39 (61%) | 1 (2%) |
| **Second fine-tune, voices side by side with a chord plan** | **48 (75%)** | **17 (27%)** |
| Real hymns, carols and chorales | 485/485 by selection | 340/485 (70%) |

**The second version learned harmony.** Three changes were made together: all four voices of a moment are written side by side, each bar starts with a chord plan and a countdown, and training runs three passes in different keys. Valid pieces rose to 75% (95% interval 63–84%) and musical ones from 1 to 17 (17–38%). The study cannot say which change mattered most.

| Valid pieces | First | Second | Real music |
|---|---:|---:|---:|
| Beats that form a common chord | 65% | 98% | 93% |
| The same after shuffling each voice's notes | 57% | 61% | 51% |
| Ends on the home note in melody and bass | 36% | 50% | 81% |
| Variety of melody note lengths (bits) | 0.48 | 0.82 | 1.17 |
| Repeated melody notes | 15% | 31% | 16% |
| Notes where voices move at different times | 5% | 3% | 32% |

Harmony is now cleaner than in the real pieces, partly because it is simpler: voices nearly always move together, as in a plain hymn. The planned chord is what sounds on 89% of beats.

**It is not reciting its training pieces.** All 48 valid melodies differ, and the longest run shared with one training piece is 27% of the tune. Tunes Qwen may remember from its original training were not checked.

## The first version

**Fine-tuning taught form.** Four voices fill every bar, end together and follow the requested key and metre in 61% of pieces (95% interval 49–72%). Keeping only the original model's first finished piece and ignoring any extra text raises it to 8 of 64.

**It did not teach harmony.** Musical was the second score fixed before the run, and this model essentially failed it.

| Valid pieces | Fine-tuned | Its own notes shuffled | Real music |
|---|---:|---:|---:|
| Beats that form a common chord | 65% | 57% | 93% |
| Ends on the home note in melody and bass | 36% | | 81% |
| Variety of melody note lengths (bits) | 0.48 | | 1.17 |
| Notes where voices move at different times | 5% | | 32% |

The voices keep time together but hardly respond to each other. Most notes are plain quarter notes.

**Copying.** No valid fine-tuned piece shares more than half its melody in one run with a training piece. The longest match is 44%.

## Listen

Same organ and tempo, nothing added.

**Second version:** [musical 4/4 carol](../examples/voices/moments-musical-carol-4-4.mp3) · [musical 3/4 carol](../examples/voices/moments-musical-carol-3-4.mp3) · [musical hymn](../examples/voices/moments-musical-hymn.mp3) · [first valid 4/4 carol](../examples/voices/moments-first-4-4.mp3) · [first valid 3/4 carol](../examples/voices/moments-first-3-4.mp3). Each is the first piece that meets its description, not a hand-picked favourite.

**Comparison:** [first version, first valid 4/4 carol](../examples/voices/tuned-first-4-4.mp3) · [first valid 3/4 carol](../examples/voices/tuned-first-3-4.mp3) · [the one musical pass](../examples/voices/tuned-only-musical-pass.mp3) · [the original's only valid piece](../examples/voices/original-only-valid.mp3) · [a real carol](../examples/voices/real-carol.mp3)

## Design

**Data.** 485 four-voice pieces from the Open Hymnal and the Bach chorales in music21, each written in two to eight keys, for 1,274 distinct examples. Carols from the held-out fold and any melody sharing ten intervals with them are excluded.

**Format.** One line per bar holds the four voices in turn, with a running beat count after each note. Wrong counts are not corrected.

**Second version.** 461 of the pieces, 439 updates, with 30 other pieces held out. Their loss fell from 0.434 to 0.390 and 0.380 after each pass, and the last pass was sampled. Prompts, seeds, sampling and scores are the same as in the first version. The chord plan and countdown are ignored when scoring.

**Training, first version.** One pass (160 updates) starting from the counting melody model. Average loss still fell from 0.33 to 0.31 between the third and fourth quarters, so the model was probably undertrained.

**Scores.** *Valid* needs readable text, four voices that fill every bar, the requested key and metre, and a clean stop. *Musical* also needs eight bars, no looping, 75% common chords, a melody range of at least seven semitones, varied note lengths and a home ending. No output is constrained, repaired or retried.

**Limits.** The original model was tested only in the first format, not in the second. One training seed. Prompts repeat four times each. Self-training was skipped by a preset time limit. Many real chorales modulate or end elsewhere, so the musical score is not an upper bound on quality.

## Reproduction

```sh
uv run --locked python experiments/voices/prepare.py
bash experiments/voices/gpu.sh
uv run --locked python experiments/voices/prepare_moments.py
bash experiments/voices/gpu.sh train_moments
uv run --locked python -m christmasgpt.fourparts
uv run --locked python experiments/voices/listen.py
```

The two GPU commands need a CUDA host and the counted self-trained adapter as runs/melody.safetensors. Copy their reports to results/voices/report.json and results/voices/moments.json. Listening needs macOS and FFmpeg.

[First report](../results/voices/report.json) · [Second report](../results/voices/moments.json) · [Analysis](../results/voices/analysis.json) · [Corpus](../results/voices/corpus.json)

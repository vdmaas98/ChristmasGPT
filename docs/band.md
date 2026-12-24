# Can Qwen write a whole band?

**Yes, with help from training.** After three runs the fine-tuned model wrote 55 of 60 songs that can be played from start to end, against 30 for the original, 13 of them mostly copies of its examples. 20 also passed the musical checks with a tune of their own, against 0.

All three runs use unconstrained sampling, no repair and no retries. A song is *valid* if it can be read, keeps time, stops and matches the request. It is *musical* if it also passes fixed checks on tune, chords and band. Those checks are no substitute for listening.

## Run 1: every note and hit written out

Four voices plus a drum cell in every bar, trained on 532 hymns, Bach chorales and carols with drums from the Groove dataset. The original model was not sampled in this run, so it says nothing about fine-tuned against original.

| | Fine-tuned | Training songs |
|---|---:|---:|
| Valid | 43 of 64 | all |
| Musical | 6 of 64 | 67% |
| Notes per beat | 0.81 | 0.96 |
| Different drum bars per song | 3.6 | 12.2 |

Harmony holds (94% of notes in the chord), but songs are static, only 17 of 43 end on the home note, and 3 have a silent part.

## Run 2: patterns, a song plan and a lively tune

Drums, bass and strum are written once as patterns; a plan says who plays in which verse. Tunes are 211 lively folk melodies and carols. The chords, grooves and plans in the training data come from hand-written rules (`experiments/band/feels.py`). The original model saw three complete examples in its prompt.

| | Fine-tuned | Original | Training songs |
|---|---:|---:|---:|
| Valid | 28 of 60 | 8 of 60 | all |
| Band and build-up in order | 28 | 8 | all |
| Musical | **0** | 6 | 228 of 231 |
| Musical and not copied | **0** | **0** | |
| Notes in the chord | 48% | 69% | 77% |
| The same with another song's chords | 46% | 65% | 49% |

All six musical songs by the original repeat an example's tune from start to finish. The fine-tuned model copies no tune (at most 18%), but its tunes have nothing to do with its chords: they fit no better than another song's chords would. Only 3 of 28 end at home. Of its pattern lines, 81% occur literally in the training data, so the grooves are mostly learned by heart.

The fine-tuned model learned the arrangement and not the tune. The likely reason is too few tunes: 211, seen three times each. Run 3 changes that, among other things.

## Run 3: more real tunes, and carols in several keys

Same format, with two more layers: a second voice that follows the tune and bells that double it. 720 tunes instead of 211, 154 of them with the arranger's own chords, and 62 versions of 17 old carols in three keys per pass. Training starts from the four-voice model, which already knew chords. It took three passes over 814 songs. These changes were made together, so the run does not show which one helped.

| | Fine-tuned | Original | Training songs |
|---|---:|---:|---:|
| Valid | **55 of 60** | 17 of 60 | all |
| Musical | **20** | 7 | all |
| Musical and not copied | **20** | **0** | |
| Notes in the chord | 76% | 58% | 81% |
| The same with another song's chords | 53% | 62% | 50% |
| Ends on the home note | 29 of 55 | 7 of 17 | all |
| Notes per beat | 1.22 | 0.92 | 1.47 |

The table counts a song as broken if the model keeps writing after its end mark. That is hard on the original, which often finished a song and then began another text. Judged up to the first end mark, the original has 30 valid songs, 9 musical, of which 0 with a tune of its own; 17 valid songs have their own tune. The fine-tuned model's counts stay the same: 55, 20 and 20.

The tunes now fit their own chords. All seven musical songs by the original in the table repeat one of its three examples exactly. The fine-tuned model shares at most 31% of a melody with any training tune, or 17 notes in a row, ignoring rhythm.

The model had also learned from folk songs, hymns and carols in earlier runs. Against all of those, the 55 valid songs share at most 23% of a melody with any one tune, rhythm included, or 30% ignoring rhythm. This finds literal copying, not a tune with a few notes changed.

Thirteen of the original's 30 valid songs mostly copy an existing tune. That is no fair contest: it had three songs in its prompt to copy, and the fine-tuned model had none. So compare only the valid songs with a tune of their own, judged up to the first end mark:

| | Fine-tuned | Original |
|---|---:|---:|
| Songs | 55 of 60 | 17 of 60 |
| Notes in the chord | 76% | 39% |
| Ends on the home note | 29 of 55 | 0 of 17 |
| Musical | 20 of 55 | 0 of 17 |

What is still weak:

- About half the songs do not end on the home note.
- 96% of its drum, bass, strum and bell lines occur literally in the training data. It picks grooves it has learned; it hardly invents any.
- Most accompaniment in the training data was written by rules in this repository, not by arrangers, so that is the style it learned.
- The song text names chords, patterns and layers. The player works out the notes of the bass, chords, second voice and doubling bells from those by fixed rules.
- The checks measure order, not beauty. The training songs were selected with the same checks.

Hear five songs, drawn at random from the 20 that passed: `examples/christmas-run/`.

Numbers: `results/band/analysis.json`, `results/band/songs-analysis.json` and `results/band/songs-analysis-2.json`. Random songs from the first two runs, not selected: `examples/band-run/` and `examples/song-run/`.

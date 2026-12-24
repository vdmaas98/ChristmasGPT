# ChristmasGPT 🎄

**Can a language model learn to write Christmas songs for a whole band?** I trained Qwen3-8B on 690 tunes and compared it with the original model.

[**Have it write a song and ride through it in 3D**](https://vdmaas98.github.io/ChristmasGPT/)

![Riding a sleigh over a song written by the trained model](docs/preview.jpg)

| 60 songs each | Original Qwen | Trained Qwen |
|---|---:|---:|
| Complete songs without breaking the notation | 50% | **92%** |
| Melody notes that fit the chords* | 39% | **76%** |
| Melodies that end on the home note* | 0% | **53%** |

\* In correct songs with a tune of their own: 17 from the original, 55 from the trained model. Another 13 of the original's songs mostly copy an example from its prompt.

The model writes the tune, chords, instruments, drum patterns and song plan as text. Code only plays it: nothing is constrained, repaired or retried. In this test the original model saw an explanation and three example songs; the trained model got one sentence. Songs are judged up to their first end mark.

**What it doesn't show:** these numbers measure order, not beauty, and nobody has compared the songs blind. About half the trained model's songs don't end on the home note, and 96% of its drum, bass, strum and bell patterns occur literally in the training data. [Method, all three runs and every weakness](docs/band.md)

On the page, both models get the prompt shown there. Songs written earlier are first tries; for a new one, either model may start over twice, but only if it wrote no tune that can be played. The original gets an explanation of the notation without a full example song. [How the page is made](app/README.md)

By [Jonathan van der Maas](https://github.com/vdmaas98).

# Earlier studies

The band is the last of a series of experiments. The older ones follow, newest first.

## Four-voice study

**Can Qwen write its own harmony?** Yes, in simple hymn style. Fine-tuned Qwen wrote a complete four-voice piece in **48 of 64** attempts, against 1 of 64 for the original model shown two examples. **17** also passed a stricter musical score, against 0. Nothing is constrained, repaired or added. [Listen and read more](docs/voices.md)

## Rhythm study

**Can Qwen write a complete, regular tune by itself?** The original model managed 0 of 128. The folk-trained model below managed 13. Rewriting the training music in one whole-number notation, teaching the model to count beats and training once on its own correct tunes raised that to **93 of 128 (73%)**, with no constraint on the output. Of all 128, 72 (56%) were also at least eight bars long without looping.

**Unedited samples:** [4/4](examples/rhythm/carol-4-4.mp3) · [3/4](examples/rhythm/carol-3-4.mp3) · [2/4](examples/rhythm/carol-2-4.mp3) · [6/8](examples/rhythm/carol-6-8.mp3) · [Rhythm experiment](docs/rhythm.md)

## Folk study

**Does a larger melody corpus help further?** One pass over 2,048 folk songs before the hymn and carol stages reduced held-out carol loss by another **7.6%**, winning on 25 of 26 carols. That includes 256 extra updates. Against a control with the same number of updates on repeated hymns, the folk recipe was still 4.9% better, winning on 17 of 26. Regular, closed free tunes rose from 0/8 to 3/8 on the earlier benchmark. Under a stricter test, where the model also writes its own headers, only 1 of 16 passed. The final carol stage no longer lowered loss.

[**Hear the unedited strict pass**](examples/folk/free.mp3) · [Folk experiment](docs/folk.md) · [Per-carol comparison](docs/folk.svg) · [Raw results](results/folk/report.json)

## Hymns or repetition

[Play Lanterns on the Amstel](examples/transfer/lanterns.mp3) · [Arrangement MIDI](examples/transfer/lanterns.mid) · [Melody ABC](examples/transfer/lanterns.abc) · [Blind listening test](docs/carol-test.html)

**Does a language model learn more from 100 different hymns or 100 repetitions of familiar carols?** On Qwen3-8B, the hymn-first recipe reduced held-out melody loss by **9.1%** versus the matched repetition control. It won on 25 of 26 melody families across five folds. Both recipes used 40 QLoRA updates. Neither yielded a rhythmically regular, explicitly closed free continuation in eight attempts each.

The featured track combines selected phrases from two metrically constrained generations. The arrangement adds harmony, celesta, harp, strings and bells. The offline blind test uses the original solo melodies and hides which training recipe produced each clip. Download the HTML and open it locally.

[Transfer experiment](docs/transfer.md) · [Per-carol comparison](docs/transfer.svg) · [Raw results](results/transfer/report.json) · [Training pipeline](experiments/transfer/train.py)

## Scaling study

**How much does model size help when there are only 26 Christmas melodies?** I tested four Qwen3 base models with 4-bit QLoRA on one NVIDIA A10G. Across five melody-family folds, the 8B model predicted held-out music most accurately. It still struggled to finish a tune on its own.

[Open the offline listening report](docs/listen.html) · [Study design](docs/scaling.md) · [Training code](experiments/scale/train.py) · [Results JSON](results/scale/summary.json)

On GitHub, download the HTML file and open it locally. Compare all 64 constrained samples with the same instrument. For a quick comparison, play the first 8B draw [before](examples/qwen8/base.mp3) and [after](examples/qwen8/adapted.mp3) fine-tuning.

![Out-of-fold melody prediction across four Qwen3 sizes](docs/scaling.svg)

**Prediction and generation tell different stories.** The 8B adapter lowered mean melody loss by 17.3% on the 26 held-out tunes. Only one of 64 free continuations across all conditions passed the rhythm check, and that sample lacked a closing barline. Restricting the next token to legal notes, durations and barlines produced 64 metrically regular eight-bar melodies. Some still looped. The grammar supplies the structure.

The project includes a specialised BART baseline, a comparison against non-Christmas hymn adaptation, a family-level leakage audit and a separate reference library of 63 seasonal scores and parts. The experiments do not establish that the generated melodies sound like Christmas to listeners.

## First BART demo

Listen to **Snowfall on the Canal** [MP3](examples/carol-study/snowfall.mp3) · [MIDI](examples/carol-study/snowfall.mid) · [ABC](examples/carol-study/snowfall.abc)

BART generated sample 2. The MIDI contains the melody. The recording adds a hand-selected chord progression and synthesised bells. This is a selected example from the pretrained model. Originality has yet to be assessed.

## Run locally

From the repository root with uv, curl and shasum installed, run

```sh
uv sync --locked
sh scripts/fetch-assets.sh
uv run --locked python -m christmasgpt.baseline runs/first
uv run --locked pytest -q
uv run --locked ruff check src tests
```

Choose a fresh output directory for each run. Try `--seed 17 --prompt "A quiet Christmas waltz in D major in 3/4 time."` after the directory. Each run saves eight ABC files and a JSON report. The command adds X:1 to decoded text as in the pilot. Only the evaluation copy receives header repairs.

## December 22 baseline

The [CPU replay](results/bart-pilot.json) matched all eight [archived samples](examples/carol-study) byte for byte with seed 42. Generation took 8.58 seconds excluding loading and evaluation. The archive includes the original scripts with their original working directory assumptions. Use the module above for new runs.

Music21 parsed 0/8 before repair and 7/8 after inserting the missing colon in L and removing stray tempo suffixes from M:3/4. Sample 3 still failed. Music21 also warned about substituting C for an unrecognised pitch. Parser acceptance alone overstates musical validity. The tests check the selected sample's 16 three-quarter bars and 74 notes.

The encoder reads the prompt. The decoder attends to the encoder output and preceding music tokens. At each step nucleus sampling keeps the most probable tokens covering 90% of probability mass and samples from their renormalised distribution. Keeping batch size and seed fixed helps reproduce that sequence of draws.

## Data and evaluation

The [BART checkpoint](https://huggingface.co/sander-wood/text-to-music) and [Open Hymnal](https://openhymnal.org/) November 2026 ABC and Christmas PDF are local, excluded from Git. The original model revision was unavailable. [SHA-256 hashes](docs/assets.sha256) identify the recovered files. The fetch script fails if upstream content changes.

The [corpus audit](docs/dataset.md) covers 346 source scores and a separate pool of 63 seasonal references. Folds are assigned by melody family before fitting. The [BART control](docs/pilot.md) compares adaptation on carols with adaptation on other hymns. The [Qwen3 study](docs/scaling.md) varies model size under one QLoRA recipe.

## Build the melody corpus

After fetching assets, run from the project root

```sh
uv run --locked python -m christmasgpt.corpus
shasum -a 256 -c results/corpus.sha256
```

See the [dataset notes](docs/dataset.md) and [counts](results/corpus.json). The checksums freeze the first fold assignments for future comparisons.

## First supervised adaptation

Listen to the same C major, 4/4 prompt with the [frozen model](examples/pilot/frozen-2.wav), [Christmas adaptation](examples/pilot/christmas-2.wav) and [hymn control](examples/pilot/hymns-2.wav). The [experiment notes](docs/pilot.md) explain the comparison.

After building and checking the corpus, choose a fresh run directory and execute

```sh
uv run --locked python -m christmasgpt.pilot runs/trial
uv run --locked python -m christmasgpt.listen runs/trial
uv run --locked python -m christmasgpt.folds
```

The first command saves the last decoder block for each adaptation and the raw generation report. The second evaluates and renders qualifying samples. The last repeats training for grouped validation and rewrites results/bart-folds.json.

## Constrained generation and Qwen LoRA

Listen to [BART](examples/arranged/bars-1.stereo.wav) and [Qwen with LoRA](examples/arranged/lora-2.stereo.wav). See [method, results and reproduction](docs/qwen.md) for what the decoder and arranger supply.

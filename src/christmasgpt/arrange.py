"""Audit the fixed C-major experiment and add a separate bell and strings arrangement."""

import json
from difflib import SequenceMatcher
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
from music21 import converter
from scipy.io import wavfile

from christmasgpt.listen import score

TRIADS = [(48, 52, 55), (50, 53, 57), (53, 57, 60), (43, 47, 50), (45, 48, 52)]


def arrange(notes, path):
    sr = 24000
    audio = np.zeros(sr * 22)

    def play(beat, midi, amp, length, bell=False):
        start = round(beat * 0.6 * sr)
        y = audio[start : start + round(length * sr)]
        t = np.arange(len(y)) / sr
        phase = 2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t
        if bell:
            wave = (
                np.sin(phase)
                + 0.35 * np.sin(2.004 * phase) * np.exp(-3 * t)
                + 0.12 * np.sin(4.01 * phase)
            )
            env = (1 - np.exp(-300 * t)) * np.exp(-3 * t / length)
        else:
            wave = np.sin(phase) + 0.4 * np.sin(1.003 * phase) + 0.22 * np.sin(2 * phase)
            env = (1 - np.exp(-9 * t)) * np.exp(-0.6 * t)
        y += amp * wave * env * np.clip((length - t) * 9, 0, 1)

    chosen = []
    for i in range(8):
        bar = [n for n in notes if 4 * i <= n.offset < 4 * i + 4]

        def fit(chord, bar=bar):
            return sum(
                float(n.quarterLength) * (1.5 if n.offset % 4 == 0 else 1)
                for n in bar
                if n.pitch.pitchClass in {p % 12 for p in chord}
            )

        chord = max(TRIADS, key=fit)
        chosen.append(chord)
        play(i * 4, chord[0] - 12, 0.17, 2.45)
        for j, p in enumerate(chord):
            play(i * 4 + j * 0.12, p, 0.12, 2.6)
            play(i * 4 + 1 + j * 0.5, p + 12, 0.085, 1.3, True)
    for n in notes:
        play(float(n.offset), n.pitch.midi + 12, 0.55, 1.1 + 0.4 * float(n.quarterLength), True)
    stereo = []
    for delay in [1771, 2411]:
        y = audio.copy()
        y[delay:] += 0.13 * audio[:-delay]
        stereo.append(y)
    mix = np.stack(stereo, axis=1)
    wavfile.write(path, sr, (mix * 28500 / np.max(np.abs(mix))).astype("int16"))
    return chosen


def main():
    rows = [
        r
        for r in map(json.loads, Path("data/processed/manifest.jsonl").read_text().splitlines())
        if r.get("abc")
    ]
    qwen = json.loads(Path("results/qwen.json").read_text())
    samples = {**json.loads(Path("results/bart-bars.json").read_text()), **qwen["samples"]}
    train = {r["id"] for r in qwen["split"]["christmas"]}
    out = Path("runs/arranged")
    out.mkdir(exist_ok=True)
    results = {}
    for name, batch in samples.items():
        results[name] = []
        for index, text in enumerate(batch):
            path = out / f"{name}-{index}"
            metrics = score(text, rows, set() if name.startswith("base") else train, path)
            if metrics.get("regular") and metrics["bars"] == 8 and "free" not in name:
                notes = list(converter.parse(text, format="abc").flatten().notes)
                events = [
                    (
                        b.pitch.midi - a.pitch.midi,
                        Fraction(b.quarterLength) / Fraction(a.quarterLength),
                    )
                    for a, b in pairwise(notes)
                ]

                def match(row, events=events):
                    rhythm = list(map(Fraction, row["rhythm"]))
                    ref = list(
                        zip(
                            row["intervals"],
                            [b / a for a, b in pairwise(rhythm)],
                            strict=True,
                        )
                    )
                    return (
                        SequenceMatcher(None, events, ref, autojunk=False).find_longest_match().size
                    )

                length, title = max((match(r), r["title"]) for r in rows)
                metrics.update(
                    longest_rhythmic_match=length,
                    source=title,
                    unique_bars=len({b.strip() for b in text.split("K:C\n")[1].split("|")[:-1]}),
                    chords=arrange(notes, path.with_suffix(".stereo.wav")),
                )
            results[name].append(metrics)
        print(
            name,
            [
                (m.get("regular"), m.get("unique_bars"), m.get("longest_rhythmic_match"))
                for m in results[name]
            ],
        )
    Path("results/arrangements.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

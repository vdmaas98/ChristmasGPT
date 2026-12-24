"""A hand-arranged 16-bar miniature built from unedited 8B phrases."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from music21 import converter, instrument, metadata, note, stream, tempo
from scipy.io import wavfile

OUT = Path("examples/transfer/lanterns")
TITLE = "Lanterns on the Amstel"
# Chords and voicings are editorial. Each tuple contains bass, then upper voices.
HARMONY = [
    (45, 52, 60, 64),
    (38, 53, 57, 62),
    (41, 53, 57, 60),
    (36, 52, 55, 60),
    (41, 52, 57, 60),
    (38, 53, 57, 62),
    (40, 52, 55, 59),
    (45, 52, 57, 60),
    (41, 53, 57, 60),
    (36, 52, 55, 60),
    (43, 55, 59, 62),
    (36, 52, 55, 60),
    (41, 52, 57, 60),
    (38, 53, 57, 62),
    (40, 52, 55, 59),
    (45, 52, 57, 60),
]
SR = 32000


def melody(samples):
    def bars(i):
        return [s.strip() for s in samples[i].split("K:C\n")[1].split("|")[:-1]]

    a, b = bars(5), bars(4)
    phrases = [a[:4], a[4:], b[:4], a[4:]]
    return (
        f"X:1\nT:{TITLE}\nM:4/4\nL:1/4\nQ:1/4=104\nK:C\n"
        + "\n".join(" | ".join(p) + " |" for p in phrases)
        + "]\n"
    )


def voices(music):
    # name, onset, duration, MIDI pitch, velocity
    for n in music.flatten().notes:
        beat = float(n.offset)
        yield (
            "Celesta",
            beat,
            float(n.quarterLength),
            n.pitch.midi + 12,
            87 if beat % 4 == 0 else 76,
        )
        if 32 <= beat < 48:
            yield "Strings", beat, float(n.quarterLength), n.pitch.midi, 40
    for i, (bass, lo, mid, hi) in enumerate(HARMONY):
        start = i * 4
        yield "Strings", start, 3.98, bass, 48
        if i >= 4:
            for pitch in (lo, mid, hi):
                yield "Strings", start, 3.92, pitch, 29 if i < 12 else 34
        figures = (
            [lo, mid, hi, mid, lo, mid, hi, mid]
            if i % 2 == 0
            else [lo, hi, mid, hi, lo, mid, hi, mid]
        )
        if i == 15:
            figures = [lo, mid, hi, mid + 12]
        for j, pitch in enumerate(figures):
            yield "Harp", start + j * 0.5, 0.48, pitch, 56 if j % 4 == 0 else 42
        if i in (3, 7, 11, 15):
            yield "Bells", start + 3, 0.98, hi + 24, 40


def seconds(beat):
    return (
        min(beat, 56) * 60 / 104 + min(max(beat - 56, 0), 4) * 60 / 98 + max(beat - 60, 0) * 60 / 85
    )


def render(events):
    mix = np.zeros((round((seconds(64) + 3) * SR), 2))
    for name, start, length, pitch, velocity in events:
        pos = round(seconds(start) * SR)
        duration = seconds(start + length) - seconds(start)
        tail = 0.45 if name == "Strings" else 1.8
        clip = mix[pos : pos + int((duration + tail) * SR)]
        t = np.arange(len(clip)) / SR
        phase = 2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t
        if name == "Strings":
            wave = (
                np.sin(phase)
                + 0.45 * np.sin(phase * 1.003)
                + 0.24 * np.sin(2 * phase)
                + 0.11 * np.sin(3 * phase)
            )
            env = (1 - np.exp(-6 * t)) * np.exp(-0.14 * t - 12 * np.maximum(0, t - duration))
            gain, pan = 0.31, 0.35
        elif name == "Harp":
            wave = np.sin(phase) + 0.33 * np.sin(2 * phase) + 0.14 * np.sin(3 * phase)
            env = (1 - np.exp(-170 * t)) * np.exp(-3.7 * t)
            gain, pan = 0.5, -0.4
        else:
            wave = (
                np.sin(phase)
                + 0.32 * np.sin(2.003 * phase) * np.exp(-4 * t)
                + 0.1 * np.sin(4.01 * phase)
            )
            env = (1 - np.exp(-260 * t)) * np.exp(-1.6 * t - 3 * np.maximum(0, t - duration))
            gain, pan = (1, 0) if name == "Celesta" else (0.54, -0.2)
        signal = wave * env * gain * (velocity / 100) ** 1.4
        clip += signal[:, None] * np.sqrt([1 - pan, 1 + pan])
    dry = mix.copy()
    for i, delay in enumerate((0.047, 0.073, 0.113, 0.171, 0.234, 0.312, 0.412)):
        n = round(delay * SR)
        mix[n:] += dry[:-n, :: (-1 if i % 2 else 1)] * (0.15 * 0.79**i)
    return (mix * 29000 / np.max(np.abs(mix))).astype("int16")


def main():
    report = json.loads(Path("results/transfer/report.json").read_text())
    abc = melody(report["samples"]["transfer"]["bars"])
    OUT.with_suffix(".abc").write_text(abc)
    music = converter.parse(abc, format="abc")
    events = list(voices(music))
    score = stream.Score()
    score.metadata = metadata.Metadata(title=TITLE)
    for name, inst in [
        ("Celesta", instrument.Celesta()),
        ("Harp", instrument.Harp()),
        ("Strings", instrument.StringInstrument()),
        ("Bells", instrument.Glockenspiel()),
    ]:
        part = stream.Part()
        part.insert(0, inst)
        if name == "Celesta":
            for beat, bpm in [(0, 104), (56, 98), (60, 85)]:
                part.insert(beat, tempo.MetronomeMark(number=bpm))
        for kind, start, length, pitch, velocity in events:
            if kind == name:
                n = note.Note(pitch, quarterLength=length)
                n.volume.velocity = velocity
                part.insert(start, n)
        score.insert(0, part)
    score.write("midi", fp=str(OUT.with_suffix(".mid")))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "master.wav"
        wavfile.write(path, SR, render(events))
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(path),
                "-metadata",
                f"title={TITLE}",
                "-b:a",
                "160k",
                str(OUT.with_suffix(".mp3")),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()

"""Play Qwen's own four voices as a band.

Every pitch in the lead, bass, chords and second voice is one Qwen wrote for that moment, moved
only by octave and, in the last verse, up a tone. Code chooses the instruments, when the bass and
chords strike, and all percussion.
"""

import json
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from christmasgpt.voices import read_moments, score, timeline
from experiments.arrange.arrange import (
    BELL,
    CRASH,
    HAT,
    KICK,
    PROGRAMS,
    SNARE,
    TOM,
    TRIANGLE,
    write_midi,
)

OUT = Path("examples/band")
# Title, sample index in the second four-voice model's output, groove, quarter notes per minute.
SONGS = [
    ("sleigh-pop", 5, "pop", 124),
    ("lantern-march", 32, "march", 108),
    ("frost-waltz", 52, "waltz", 144),
]
# Strikes in quarter notes from the start of the bar.
GROOVES = {
    "pop": {
        "bass": ((0, 0.7), (1.5, 0.45), (2, 0.7), (3.5, 0.45)),
        "chords": ((0.5, 0.3), (1, 0.3), (1.5, 0.3), (2.5, 0.3), (3, 0.3), (3.5, 0.3)),
        "kick": (0, 1.5, 2),
        "snare": (1, 3),
        "bell": (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5),
        "hat": (0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5),
        "leads": ("musicbox", "flute", "brass"),
        "comp": "piano",
    },
    "march": {
        "bass": ((0, 0.6), (1, 0.6), (2, 0.6), (3, 0.6)),
        "chords": ((0.5, 0.25), (1.5, 0.25), (2.5, 0.25), (3.5, 0.25)),
        "kick": (0, 2),
        "snare": (0, 0.5, 0.75, 1, 1.5, 2, 2.25, 2.5, 3, 3.25, 3.5, 3.75),
        "bell": (0, 1, 2, 3),
        "hat": (),
        "leads": ("flute", "clarinet", "brass"),
        "comp": "pizzicato",
    },
    "waltz": {
        "bass": ((0, 1.2),),
        "chords": ((1, 0.45), (2, 0.45)),
        "kick": (0,),
        "snare": (),
        "bell": (1, 2, 2.5),
        "hat": (),
        "leads": ("musicbox", "violin", "flute"),
        "comp": "piano",
    },
}


def arrange(text, groove, bpm):
    rng = random.Random(42)
    style = GROOVES[groove]
    _, metre, voices = read_moments(text)
    unit = {"4/4": 4, "3/4": 3}[metre]
    if (groove == "waltz") != (unit == 3):
        raise ValueError("Groove does not fit the metre")
    first = sum(n for _, n in voices["S"][0]) / 4
    pickup = first if first < unit else 0
    lines = {
        v: [(a / 4 - pickup, b / 4 - pickup, p) for a, b, p in timeline(bars) if p is not None]
        for v, bars in voices.items()
    }
    end = max(b for line in lines.values() for _, b, _ in line)
    bars = int(-(-end // unit))
    length = bars * unit
    parts = {}

    def add(part, beat, pitch, velocity, duration):
        if part == "drums" and pitch in (BELL, HAT, TRIANGLE):
            velocity *= 1.45
        velocity = max(1, min(127, round(velocity + rng.uniform(-5, 5))))
        parts.setdefault(part, []).append((beat, pitch, velocity, duration))

    def at(voice, t):
        """The note this voice is singing at a moment, looking into the next verse's pickup."""
        for moment in (t, t - length):
            for a, b, p in lines[voice]:
                if a <= moment + 1e-6 < b:
                    return p
        return None

    def fold(pitch, low):
        return low + (pitch - low) % 12

    def chord(t, low):
        return sorted({fold(p, low) for v in "BATS" if (p := at(v, t)) is not None})

    def backing(start, count, level, shift):
        for i in range(count):
            t = start + i * unit
            fill = i % 4 == 3 or i == count - 1
            for beat, d in style["bass"]:
                if (p := at("B", i * unit + beat)) is not None:
                    add("bass", t + beat, fold(p + shift, 33), 92, d)
            for beat, d in style["chords"]:
                if level or beat % 1 == 0:
                    for p in chord(i * unit + beat, 55 - shift):
                        add(style["comp"], t + beat, p + shift, 60 + 8 * level, d)
            if level:
                for beat in range(unit):
                    for p in chord(i * unit + beat, 55 - shift):
                        add("strings", t + beat, p + shift, 42 + 12 * level, 1.02)
            if groove == "waltz" and (level == 2 or i % 2):
                for k in range(6):
                    notes = chord(i * unit + k / 2, 67 - shift)
                    if notes:
                        order = (*range(len(notes)), *range(len(notes) - 2, 0, -1))
                        add("harp", t + k / 2, notes[order[k % len(order)]] + shift, 60, 0.6)
            for beat in style["bell"]:
                if level or beat % 1 == 0:
                    add("drums", t + beat, BELL, 80 if beat % 1 == 0 else 58, 0.2)
            if groove == "waltz":
                add("drums", t, TRIANGLE, 62, 0.8)
            if level:
                for beat in style["kick"]:
                    if beat % 1 == 0 or i % 2:
                        add("drums", t + beat, KICK, 100, 0.2)
                for beat in style["hat"]:
                    add("drums", t + beat, HAT, 44 if beat % 1 == 0 else 62, 0.1)
                snare = [b for b in style["snare"] if not (fill and b >= unit - 1)]
                for beat in snare:
                    accent = groove == "pop" or beat % 1 == 0
                    add("drums", t + beat, SNARE, 92 if accent else 54, 0.1)
                if fill:
                    for k, p in enumerate((SNARE, SNARE, TOM + 2, TOM)):
                        add("drums", t + unit - 1 + k / 4, p, 70 + 9 * k, 0.2)
            if level == 2 and i % 8 == 0:
                add("drums", t, CRASH, 86, 2)

    intro = 2 if unit == 4 else 4
    backing(0, intro, 0, 0)
    repeats = 3 if length * 60 / bpm < 26 else 2
    for r in range(repeats):
        start = intro * unit + r * length
        final = r == repeats - 1
        shift, level = (2, 2) if final else (0, r)
        lead = style["leads"][2 if final else r]
        backing(start, bars, level, shift)
        low = min(p for _, _, p in lines["S"])
        octave = 12 * max(0, -(-(60 - low) // 12)) + (12 if lead in ("musicbox", "flute") else 0)
        for a, b, p in lines["S"]:
            accent = 8 if a % unit == 0 else 0
            add(lead, start + a, p + shift + octave, 94 + accent, (b - a) * 0.94)
            if final:
                add("bells", start + a, p + shift + octave + 12, 64 + accent, b - a)
        if r:
            for a, b, p in lines["A"]:
                add("clarinet", start + a, p + shift, 64, (b - a) * 0.95)
    stop = intro * unit + repeats * length
    last = {v: line[-1][2] + 2 for v, line in lines.items()}
    for part, low in (("strings", 55), ("piano", 60), ("bells", 84)):
        for k, p in enumerate(sorted({fold(p, low) for p in last.values()})):
            add(part, stop + k * 0.06, p, 84, 4)
    add("bass", stop, fold(last["B"], 33), 96, 4)
    add("drums", stop, CRASH, 92, 3)
    add("drums", stop, KICK, 100, 0.3)
    return parts, stop


def main():
    report = json.loads(Path("results/voices/moments.json").read_text())
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        tool = f"{tmp}/render"
        subprocess.run(
            ["clang", "-fobjc-arc", "-O2", "experiments/arrange/render.m", "-o", tool]
            + ["-framework", "Foundation", "-framework", "AVFoundation"]
            + ["-framework", "AudioToolbox"],
            check=True,
        )
        for title, index, groove, bpm in SONGS:
            sample = report["samples"]["moments"][index]
            text = sample["text"].strip()
            if not score(sample["prompt"], text, sample["ended"], read_moments)["musical"]:
                raise ValueError(f"{title} did not pass")
            parts, stop = arrange(text, groove, bpm)
            beat = 60 / bpm
            song = {"seconds": (stop + 4) * beat + 3, "parts": []}
            for name, events in parts.items():
                program, gain, pan = PROGRAMS[name]
                notes = [[max(0, b * beat), p, v, d * beat] for b, p, v, d in events]
                song["parts"].append(
                    {"name": name, "program": program, "drums": name == "drums"}
                    | {"gain": gain, "pan": pan, "events": notes}
                )
            Path(f"{tmp}/song.json").write_text(json.dumps(song))
            subprocess.run([tool, f"{tmp}/song.json", f"{tmp}/song.wav"], check=True)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", f"{tmp}/song.wav"]
                + ["-af", "loudnorm=I=-15:TP=-1.5", "-ar", "44100", "-b:a", "192k"]
                + [str(OUT / f"{title}.mp3")],
                check=True,
            )
            write_midi(parts, bpm, OUT / f"{title}.mid")
            (OUT / f"{title}.txt").write_text(f"{sample['prompt']}\n{text}\n")
            print(title, round(song["seconds"]), "s", {k: len(v) for k, v in parts.items()})


if __name__ == "__main__":
    main()

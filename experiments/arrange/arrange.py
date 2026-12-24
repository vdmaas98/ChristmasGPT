"""Arrange Qwen melodies. The melody is untouched apart from octave and key; the rest is added.

Chords are fitted to the melody. Bass, chords, drums, bells and strings are written by rule.
"""

import json
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from music21 import converter

OUT = Path("examples/arrangements")
# Title, sample index in the final model's output, groove, quarter notes per minute.
SONGS = [
    ("snow-parade", 76, "pop", 126),
    ("amstel-march", 109, "march", 112),
    ("candle-waltz", 85, "waltz", 152),
]
# Scale degree in semitones, chord tones, and a small preference for plain harmony.
CHORDS = {
    "I": ((0, 4, 7), 0.35),
    "IV": ((5, 9, 0), 0.25),
    "V": ((7, 11, 2), 0.25),
    "vi": ((9, 0, 4), 0.15),
    "ii": ((2, 5, 9), 0.1),
    "iii": ((4, 7, 11), -0.1),
}
MOVES = {("V", "I"), ("IV", "V"), ("ii", "V"), ("I", "vi"), ("vi", "IV"), ("I", "IV"), ("IV", "I")}
KICK, SNARE, HAT, CRASH, TOM, TAMB, BELL, TRIANGLE = 36, 38, 42, 49, 45, 54, 83, 81


def harmonise(notes, tonic, unit, bars, step, table=CHORDS, home="I", moves=MOVES):
    """Best chord path by overlap with the melody, ending dominant to tonic where it fits."""
    count = round(bars * unit / step)
    paths = {name: (0.0, []) for name in table}
    for i in range(count):
        fits = {}
        for name, (tones, bias) in table.items():
            total = bias
            for start, length, pitch in notes:
                overlap = min(start + length, (i + 1) * step) - max(start, i * step)
                if overlap > 0:
                    inside = (pitch - tonic) % 12 in tones
                    accent = 1.6 if start % step == 0 else 1
                    total += overlap / step * accent * (1 if inside else -0.8)
            if i in (0, count - 1):
                total += 3 * (name == home)
            fits[name] = total
        paths = {
            name: max(
                (
                    score + fits[name] + 0.3 * ((prev, name) in moves) - 0.25 * (prev == name),
                    [*path, name],
                )
                for prev, (score, path) in paths.items()
            )
            for name in table
        }
    return max(paths.values())[1]


def arrange(abc, groove, bpm):
    rng = random.Random(42)
    score = converter.parse(abc, format="abc").flatten()
    unit = score.getElementsByClass("TimeSignature")[0].barDuration.quarterLength
    tonic = score.getElementsByClass("KeySignature")[0].asKey().tonic.pitchClass
    melody = [(float(n.offset), float(n.quarterLength), n.pitch.midi) for n in score.notes]
    first = abc.strip().split("\n")[-1].split("|")[0]
    pickup = sum(int("".join(c for c in n if c.isdigit())) for n in first.split()) / 4
    if pickup == unit:
        pickup = 0
    bars = round(float(score.highestTime) / unit)
    melody = [(s - pickup, d, p) for s, d, p in melody]
    step = 2 if unit == 4 else unit
    # The pickup belongs to the previous bar, so harmonise it at the end of the loop.
    loop = [(s % (bars * unit), d, p) for s, d, p in melody]
    chords = harmonise(loop, tonic, unit, bars, step)
    parts = {}
    length = bars * unit
    intro = 4 * unit if unit < 4 else 2 * unit
    repeats = 3 if length * 60 / bpm < 26 else 2

    def add(part, beat, pitch, velocity, duration):
        if part == "drums" and pitch in (BELL, HAT, TRIANGLE):
            velocity *= 1.45  # These sit far below the drums in the built-in kit.
        velocity = max(1, min(127, round(velocity + rng.uniform(-5, 5))))
        parts.setdefault(part, []).append((beat, pitch, velocity, duration))

    def voicing(name, shift, low):
        tones = [(tonic + shift + t) % 12 for t in CHORDS[name][0]]
        return sorted(low + (t - low) % 12 for t in tones)

    def backing(start, names, level, shift, fill):
        """One section. Level 0 is sparse, 1 has the groove and 2 is full."""
        for i, name in enumerate(names):
            t = start + i * step
            root = 36 + (tonic + shift + CHORDS[name][0][0]) % 12
            chord = voicing(name, shift, 55)
            last_bar = fill and t + step >= start + len(names) * step - 1e-6
            if level:
                for p in chord:
                    add("strings", t, p, 44 + 12 * level, step * 0.98)
            if groove == "pop":
                for beat, p in ((0, root), (0.75, root), (1.5, root + 7)):
                    add("bass", t + beat, p, 88, 0.45)
                for beat in (0.5, 1, 1.5) if level else (0, 1):
                    for p in chord:
                        add("piano", t + beat, p, 58 + 8 * level, 0.3)
                for k in range(4):
                    add("drums", t + k / 2, BELL, 82 if k % 2 == 0 else 58, 0.2)
                    if level:
                        add("drums", t + k / 2, HAT, 62 if k % 2 else 44, 0.1)
                if level:
                    add("drums", t, KICK, 104, 0.2)
                    if i % 2:
                        add("drums", t + 0.75, KICK, 80, 0.2)
                    add("drums", t + 1, SNARE, 96, 0.2)
                if last_bar:
                    for k, p in enumerate((SNARE, SNARE, TOM + 2, TOM)):
                        add("drums", t + 1 + k / 4, p, 78 + 9 * k, 0.2)
            elif groove == "march":
                add("bass", t, root, 92, 0.6)
                add("bass", t + 1, root + 7, 80, 0.6)
                for beat in (0.5, 1.5):
                    for p in chord:
                        add("pizzicato", t + beat, p, 70 + 8 * level, 0.25)
                if level:
                    add("drums", t, KICK, 98, 0.2)
                    pattern = (
                        (0, 0.5, 0.75, 1, 1.5) if i % 2 == 0 else (0, 0.25, 0.5, 1, 1.25, 1.5, 1.75)
                    )
                    for beat in pattern:
                        add("drums", t + beat, SNARE, 84 if beat % 1 == 0 else 54, 0.1)
                for k in range(4 if level == 2 else 2):
                    add("drums", t + k * 2 / (4 if level == 2 else 2), BELL, 74, 0.2)
                if last_bar:
                    for k in range(8):
                        add("drums", t + k / 4, SNARE, 52 + 7 * k, 0.1)
            else:
                add("bass", t, root if i % 2 == 0 else root + 7, 92, 1.2)
                for beat in (1, 2):
                    for p in chord:
                        add("piano", t + beat, p, 56 + 9 * level, 0.45)
                run = [chord[0], chord[1], chord[2], chord[0] + 12, chord[2], chord[1]]
                if i % 2 or level == 2:
                    for k, p in enumerate(run):
                        add("harp", t + k / 2, p + 12, 54 + 6 * level, 0.6)
                add("drums", t, TRIANGLE, 62, 0.8)
                if level:
                    add("drums", t, KICK, 74, 0.2)
                    for beat in (1, 2, 2.5) if i % 2 else (1, 2):
                        add("drums", t + beat, BELL, 72, 0.2)
        if level == 2:
            add("drums", start, CRASH, 86, 2)

    backing(0, (["I", "vi", "IV", "V"] * 4)[: round(intro / step)], 0, 0, True)
    leads = {
        "pop": ("musicbox", "flute", "brass"),
        "march": ("flute", "clarinet", "brass"),
        "waltz": ("musicbox", "violin", "flute"),
    }[groove]
    for r in range(repeats):
        start = intro + r * length
        final = r == repeats - 1
        shift = 2 if final and r else 0  # Lift the last verse by a whole tone.
        level = min(r, 2) if not final else 2
        lead = leads[r] if not final else leads[2]
        backing(start, chords, level, shift, not final)
        for s, d, p in melody:
            octave = 12 if lead in ("musicbox", "flute") else 0
            accent = 8 if s % unit == 0 else 0
            add(lead, start + s, p + shift + octave, 92 + accent, d * 0.94)
            if final:
                add("bells", start + s, p + shift + 24, 66 + accent, d)
            if r and d >= 1 and s >= 0:
                # A second voice on longer notes, a chord tone at least a third below.
                name = chords[int(s // step) % len(chords)]
                tones = {(tonic + shift + t) % 12 for t in CHORDS[name][0]}
                low = next(q for q in range(p + shift - 3, 0, -1) if q % 12 in tones)
                add("clarinet" if lead != "clarinet" else "violin", start + s, low, 66, d * 0.95)
    end = intro + repeats * length
    shift = 2 if repeats > 1 else 0
    for part, low in (("strings", 55), ("piano", 60), ("bells", 84)):
        for k, p in enumerate(voicing("I", shift, low)):
            add(part, end + k * 0.06, p, 84, 4)
    add("bass", end, 36 + (tonic + shift) % 12, 96, 4)
    add("drums", end, CRASH, 92, 3)
    add("drums", end, KICK, 100, 0.3)
    return parts, end, chords


PROGRAMS = {
    "musicbox": (10, 0.85, 0.0),
    "flute": (73, 0.36, 0.0),
    "clarinet": (71, 0.5, -0.35),
    "violin": (40, 0.8, 0.1),
    "brass": (61, 1.0, 0.0),
    "bells": (9, 1.0, 0.3),
    "strings": (48, 0.6, 0.0),
    "piano": (0, 1.0, -0.25),
    "pizzicato": (45, 1.0, 0.3),
    "harp": (46, 1.0, 0.35),
    "bass": (32, 0.75, 0.0),
    "drums": (0, 1.0, 0.0),
}


def write_midi(parts, bpm, path):
    """Minimal type 1 file with one track per instrument at 480 ticks per quarter."""

    def varlen(n):
        out = [n & 127]
        while n := n >> 7:
            out.insert(0, n & 127 | 128)
        return bytes(out)

    def chunk(tag, data):
        return tag + len(data).to_bytes(4, "big") + data

    tracks = []
    for i, (name, events) in enumerate(parts.items()):
        label = name.encode()
        data = b"\x00\xff\x03" + varlen(len(label)) + label
        if i == 0:
            data += b"\x00\xff\x51\x03" + round(60_000_000 / bpm).to_bytes(3, "big")
        channel = 9 if name == "drums" else i if i < 9 else i + 1
        data += bytes([0, 0xC0 | channel, PROGRAMS[name][0]])
        timed = []
        for beat, pitch, velocity, duration in events:
            timed.append((round(beat * 480), 1, pitch, velocity))
            timed.append((round((beat + duration) * 480), 0, pitch, 0))
        now = 0
        for tick, on, pitch, velocity in sorted(timed):
            data += varlen(tick - now) + bytes([(0x90 if on else 0x80) | channel, pitch, velocity])
            now = tick
        tracks.append(chunk(b"MTrk", data + b"\x00\xff\x2f\x00"))
    header = b"".join(n.to_bytes(2, "big") for n in (1, len(tracks), 480))
    path.write_bytes(chunk(b"MThd", header) + b"".join(tracks))


def main():
    samples = json.loads(Path("results/rhythm/counted.json").read_text())["samples"]["counted_self"]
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
            abc = samples[index]["text"].strip()
            parts, end, chords = arrange(abc, groove, bpm)
            beat = 60 / bpm
            song = {
                "seconds": (end + 4) * beat + 3,
                "parts": [
                    {
                        "name": name,
                        "program": PROGRAMS[name][0],
                        "drums": name == "drums",
                        "gain": PROGRAMS[name][1],
                        "pan": PROGRAMS[name][2],
                        "events": [[max(0, b * beat), p, v, d * beat] for b, p, v, d in events],
                    }
                    for name, events in parts.items()
                ],
            }
            Path(f"{tmp}/song.json").write_text(json.dumps(song))
            subprocess.run([tool, f"{tmp}/song.json", f"{tmp}/{title}.wav"], check=True)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", f"{tmp}/{title}.wav"]
                + ["-af", "loudnorm=I=-15:TP=-1.5", "-ar", "44100", "-b:a", "192k"]
                + [
                    "-metadata",
                    f"title={title.replace('-', ' ').title()}",
                    str(OUT / f"{title}.mp3"),
                ],
                check=True,
            )
            write_midi(parts, bpm, OUT / f"{title}.mid")
            (OUT / f"{title}.abc").write_text(abc + "\n")
            print(title, round(song["seconds"]), "s", " ".join(chords), flush=True)


if __name__ == "__main__":
    main()

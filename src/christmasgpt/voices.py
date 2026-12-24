"""Four-voice text format, reader and scorer. Uses only the standard library.

Each line is one bar holding all voices. A note is ABC pitch, length in sixteenths and the
position it reaches in the bar. Accidentals apply to one note only. Nothing here repairs text.
"""

import math
import re
from collections import Counter
from fractions import Fraction
from itertools import pairwise

ORDER = "SBAT"
STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FIFTHS = {"Cb": -7, "Gb": -6, "Db": -5, "Ab": -4, "Eb": -3, "Bb": -2, "F": -1, "C": 0, "G": 1}
FIFTHS |= {"D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7, "G#": 8, "D#": 9, "A#": 10}
SIGNS = {"_": -1, "=": 0, "^": 1, "": None}
NOTE = re.compile(r"(?:([=_^]?)([A-Ga-g])([,']*)|z)([1-9]\d?)@(\d+)")
REQUEST = re.compile(r"key of ([A-G][#b]?m?) in (\d+/\d+) time")
TRIADS = [
    (0, 4, 7),
    (0, 3, 7),
    (0, 3, 6),
    (0, 4, 7, 10),
    (0, 3, 7, 10),
    (0, 4, 7, 11),
    (0, 3, 6, 10),
]
HARMONIES = [frozenset((r + t) % 12 for t in c) for c in TRIADS for r in range(12)]


def signature(key):
    count = FIFTHS[key.removesuffix("m")] - 3 * key.endswith("m")
    alter = dict.fromkeys("CDEFGAB", 0)
    for letter in "FCGDAEB"[: max(0, count)]:
        alter[letter] = 1
    for letter in "BEADGCF"[: max(0, -count)]:
        alter[letter] = -1
    return alter


def spell(letter, alter, octave, key):
    """ABC text for a note, with an accidental only where the key differs."""
    mark = "" if signature(key)[letter] == alter else {-1: "_", 0: "=", 1: "^"}[alter]
    if octave >= 5:
        return mark + letter.lower() + "'" * (octave - 5)
    return mark + letter + "," * (4 - octave)


def midi(sign, letter, marks, key):
    alter = SIGNS[sign] if sign else signature(key)[letter.upper()]
    octave = 5 if letter.islower() else 4
    octave += marks.count("'") - marks.count(",")
    return 12 * (octave + 1) + STEPS[letter.upper()] + alter


def write(key, metre, voices):
    """voices maps S, A, T and B to bars of (pitch text or z, length)."""
    unit = int(16 * Fraction(metre))
    first = sum(n for _, n in voices["S"][0])
    last = sum(n for _, n in voices["S"][-1])
    lines = [f"M:{metre}", "L:1/16", f"K:{key}", f"N:start {unit - first} end {last}"]
    for i in range(len(voices["S"])):
        cells = []
        for name in ORDER:
            position = unit - first if i == 0 else 0
            notes = []
            for pitch, length in voices[name][i]:
                position += length
                notes.append(f"{pitch}{length}@{position}")
            cells.append(f"{name}: " + " ".join(notes))
        lines.append(" ; ".join(cells))
    return "\n".join(lines) + "\n|]"


def read(text):
    """Return key, metre and per-voice bars of (midi or None, length), or raise ValueError."""
    lines = [line.strip() for line in text.strip().split("\n")]
    head = [
        re.fullmatch(p, line)
        for p, line in zip(
            (r"M:(\d+/\d+)", r"L:1/16", r"K:([A-G][#b]?m?)", r"N:start \d+ end \d+"),
            lines,
            strict=False,
        )
    ]
    if len(head) < 4 or not all(head):
        raise ValueError("header")
    if lines[-1] != "|]":
        raise ValueError("no ending")
    metre, key = head[0][1], head[2][1]
    if key.removesuffix("m") not in FIFTHS:
        raise ValueError("header")
    voices = {name: [] for name in ORDER}
    for line in lines[4:-1]:
        cells = line.split(" ; ")
        if [c[:3] for c in cells] != [f"{name}: " for name in ORDER]:
            raise ValueError("voices")
        for name, cell in zip(ORDER, cells, strict=True):
            bar = []
            for token in cell[3:].split():
                m = NOTE.fullmatch(token)
                if not m:
                    raise ValueError("notation")
                pitch = midi(m[1], m[2], m[3], key) if m[2] else None
                bar.append((pitch, int(m[4])))
            voices[name].append(bar)
    return key, metre, voices


QUALITIES = {(0, 4, 7): "", (0, 3, 7): "m", (0, 3, 6): "o", (0, 4, 7, 10): "7"}
QUALITIES |= {(0, 3, 7, 10): "m7", (0, 4, 7, 11): "maj7", (0, 3, 6, 10): "o7"}
SHARP = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")
FLAT = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


def beat(metre):
    return {"6/8": 6, "2/2": 8, "3/2": 8}.get(metre, 4)


def chord_name(weights, bass, key):
    """Simplest chord that explains the sounding time on a beat, preferring the bass as root."""
    if not weights:
        return "z"
    best = None
    for tones, quality in QUALITIES.items():
        for root in range(12):
            chord = {(root + t) % 12 for t in tones}
            inside = sum(w for p, w in weights.items() if p in chord)
            missing = sum(p not in weights for p in chord)
            rank = 2 * inside - sum(weights.values()) - 1.5 * missing - 0.5 * len(tones)
            rank += 1.0 * (root == bass)
            if best is None or rank > best[0]:
                best = (rank, root, quality)
    names = FLAT if sum(signature(key).values()) < 0 else SHARP
    return names[best[1]] + best[2]


def write_moments(key, metre, voices):
    """One line per bar: bars left, chord on each beat, then every moment with all four voices.

    A moment is the position in the bar and one entry per voice in the order S, B, A, T.
    A dot means the voice is still holding its note.
    """
    unit, step = int(16 * Fraction(metre)), beat(metre)
    count = len(voices["S"])
    first = sum(n for _, n in voices["S"][0])
    last = sum(n for _, n in voices["S"][-1])
    lines = [f"M:{metre}", "L:1/16", f"K:{key}", f"N:start {unit - first} end {last} bars {count}"]
    for i in range(count):
        begin = unit - first if i == 0 else 0
        moments, sounding = {}, []
        for v, name in enumerate(ORDER):
            position = begin
            for pitch, length in voices[name][i]:
                moments.setdefault(position, ["."] * 4)[v] = f"{pitch}{length}"
                m = re.fullmatch(r"([=_^]?)([A-Ga-g])([,']*)", pitch)
                if m:
                    sounding.append((position, position + length, midi(*m.groups(), key), name))
                position += length
        chords = []
        for t in range(begin - begin % step, position, step):
            weights, low = {}, None
            for a, b, p, _ in sounding:
                overlap = min(b, t + step) - max(a, t)
                if overlap > 0:
                    weights[p % 12] = weights.get(p % 12, 0) + overlap / step
                    low = p if low is None else min(low, p)
            chords.append(chord_name(weights, None if low is None else low % 12, key))
        body = " / ".join(f"{t}: " + " ".join(moments[t]) for t in sorted(moments))
        lines.append(f"{count - i} [{' '.join(chords)}] {body}")
    return "\n".join(lines) + "\n|]"


ENTRY = re.compile(r"(?:([=_^]?)([A-Ga-g])([,']*)|z)([1-9]\d?)")


def read_moments(text):
    """Strict reader for write_moments. The chord plan and countdown never change the notes."""
    lines = [line.strip() for line in text.strip().split("\n")]
    patterns = (r"M:(\d+/\d+)", r"L:1/16", r"K:([A-G][#b]?m?)", r"N:start (\d+) end \d+ bars \d+")
    head = [re.fullmatch(p, line) for p, line in zip(patterns, lines, strict=False)]
    if len(head) < 4 or not all(head):
        raise ValueError("header")
    if lines[-1] != "|]":
        raise ValueError("no ending")
    metre, key, begin = head[0][1], head[2][1], int(head[3][1])
    if key.removesuffix("m") not in FIFTHS:
        raise ValueError("header")
    voices = {name: [] for name in ORDER}
    for i, line in enumerate(lines[4:-1]):
        m = re.fullmatch(r"\d+ \[[^\]]*\] (.+)", line)
        if not m:
            raise ValueError("notation")
        reached = dict.fromkeys(ORDER, begin if i == 0 else 0)
        for name in ORDER:
            voices[name].append([])
        for moment in m[1].split(" / "):
            at, _, body = moment.partition(": ")
            entries = body.split(" ")
            if not at.isdigit() or len(entries) != 4:
                raise ValueError("notation")
            for name, entry in zip(ORDER, entries, strict=True):
                if entry == ".":
                    if reached[name] <= int(at):
                        raise ValueError("voices out of step")
                    continue
                n = ENTRY.fullmatch(entry)
                if not n:
                    raise ValueError("notation")
                if reached[name] != int(at):
                    raise ValueError("voices out of step")
                pitch = midi(n[1], n[2], n[3], key) if n[2] else None
                voices[name][-1].append((pitch, int(n[4])))
                reached[name] += int(n[4])
    return key, metre, voices


def plans(text):
    """The chord names written for each bar, for checking whether the notes follow them."""
    return [m[1].split() for m in re.finditer(r"(?m)^\d+ \[([^\]]*)\]", text)]


def rhythm(metre, voices):
    """Every voice fills every bar; a pickup is completed by the last bar."""
    unit = 16 * Fraction(metre)
    lengths = {tuple(sum(n for _, n in bar) for bar in bars) for bars in voices.values()}
    if len(lengths) != 1:
        return False
    bars = next(iter(lengths))
    if len(bars) > 1 and bars[0] + bars[-1] == unit:
        bars = bars[1:-1]
    return bool(bars) and all(b == unit for b in bars)


def timeline(bars):
    now, out = 0, []
    for bar in bars:
        for pitch, length in bar:
            out.append((now, now + length, pitch))
            now += length
    return out


def features(key, voices):
    """Descriptive measures of musical interest, computed alike for data and models."""
    lines = {k: timeline(v) for k, v in voices.items()}
    end = min(line[-1][1] for line in lines.values())
    fits = beats = 0
    for t in range(0, end, 4):
        sounding = {p % 12 for x in lines.values() for a, b, p in x if a <= t < b and p is not None}
        if len(sounding) >= 2:
            beats += 1
            fits += any(sounding <= h for h in HARMONIES)
    tonic = (STEPS[key[0]] + key.count("#") - key.count("b")) % 12
    tune = [p for _, _, p in lines["S"] if p is not None]
    bass = [p for _, _, p in lines["B"] if p is not None]
    lengths = Counter(b - a for a, b, _ in lines["S"])
    n = sum(lengths.values())
    patterns = [tuple(length for _, length in bar) for bar in voices["S"]]
    onsets = [{a for a, _, _ in x} for x in lines.values()]
    return {
        "chord_share": fits / beats if beats else 0,
        "ends_home": bool(tune and bass) and tune[-1] % 12 == tonic and bass[-1] % 12 == tonic,
        "range": max(tune) - min(tune) if tune else 0,
        "length_entropy": -sum(c / n * math.log2(c / n) for c in lengths.values()),
        "rhythm_patterns": len(set(patterns)) / len(patterns),
        "repeated_notes": sum(a == b for a, b in pairwise(tune)) / max(1, len(tune) - 1),
        "independent": 1 - len(set.intersection(*onsets)) / len(set.union(*onsets)),
        "bars": len(patterns),
        "distinct_bars": len({str([voices[v][i] for v in ORDER]) for i in range(len(patterns))})
        / len(patterns),
    }


def score(prompt, text, ended, reader=read):
    """valid: complete, on request and in time. musical: also varied, harmonious and resolved."""
    result = {"valid": False, "musical": False}
    try:
        key, metre, voices = reader(text)
        if not voices["S"]:
            raise ValueError("empty")
        result["rhythm"] = rhythm(metre, voices)
        if not result["rhythm"]:
            raise ValueError("bar lengths")
        if len(voices["S"]) < 4:
            raise ValueError("too short")
        if REQUEST.search(prompt).groups() != (key, metre):
            raise ValueError("wrong key or metre")
        if not ended:
            raise ValueError("did not stop")
    except ValueError as error:
        result["failure"] = str(error)
        return result
    f = result["features"] = features(key, voices)
    result["valid"] = True
    result["musical"] = (
        f["bars"] >= 8
        and f["distinct_bars"] >= 0.5
        and f["chord_share"] >= 0.75
        and f["ends_home"]
        and f["range"] >= 7
        and f["length_entropy"] >= 0.7
    )
    return result

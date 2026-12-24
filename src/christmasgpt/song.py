"""Song format: a tune with chords, one-bar patterns and a plan. Uses only the standard library.

    M:4/4                                   metre, always four quarter notes
    L:1/16
    K:G
    N:start 0 end 16 bars 16                as in the four-voice format
    Q:120
    D:rock
    I:double bass, piano, strings, clarinet who plays bass, strum, pad and second
    drums A {K 0 8, S 4 12, H 0 4 8 12}     one bar of sixteenths, repeated
    drums B {...}
    fill {...}                              replaces drums before each phrase end
    bells {J 0 4 8 12}
    bass 0: r8 / 8: f8                      root, third or fifth of the chord at that moment
    strum 4: x4 / 12: x4                    the whole chord
    intro [G Em] [C D]: strum, bells        chords per half bar, then who plays
    verse flute: bass, strum
    verse brass up 2: bass, strum, pad, bells, drums B
    16 [G D] 0: B4 / 4: d8 / 12: c4         bars left, two chords, the tune
    ...
    |]

The layer "second" follows the tune on notes of a beat or longer, on the nearest chord tone at
least a third below. "sparkle" doubles the tune an octave up on bells.

expand() only repeats what is written. It invents no notes and repairs nothing. In the very last
bar every layer plays its first stroke and holds it.
"""

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import pairwise

from christmasgpt.band import PROGRAMS, SOUNDS, read_cell
from christmasgpt.voices import FIFTHS, QUALITIES, STEPS, midi

LEADS = dict(PROGRAMS) | {"music box": 10, "pizzicato": 45}
LAYERS = ("bass", "strum", "pad", "bells", "drums A", "drums B", "second", "sparkle")
NAMED = {name: tones for tones, name in QUALITIES.items()}
CHORD = re.compile(r"([A-G])([#b]?)(maj7|m7|o7|m|o|7|)")
REQUEST = re.compile(r"key of ([A-G][#b]?m?) in 4/4 time with a ([a-z]+) beat")
HEADER = (
    r"M:4/4",
    r"L:1/16",
    r"K:([A-G][#b]?m?)",
    r"N:start (\d+) end (\d+) bars (\d+)",
    r"Q:(\d{2,3})",
    r"D:([a-z]+)",
    r"I:([a-z ]+), ([a-z ]+), ([a-z ]+), ([a-z ]+)",
    r"drums A \{([^}]*)\}",
    r"drums B \{([^}]*)\}",
    r"fill \{([^}]*)\}",
    r"bells \{J((?: \d+)+)\}",
    r"bass (.+)",
    r"strum (.+)",
    r"intro ((?:\[[^\]]*\] ?)+): (.+)",
)


def chord(name):
    """Pitch classes with the root first, or None for silence."""
    if name == "z":
        return None
    m = CHORD.fullmatch(name)
    if not m:
        raise ValueError("chord")
    root = STEPS[m[1]] + (m[2] == "#") - (m[2] == "b")
    return [(root + t) % 12 for t in NAMED[m[3]]]


def pair(text):
    names = text.split(" ")
    if len(names) != 2:
        raise ValueError("chord")
    return [chord(n) for n in names]


def strokes(text, marks):
    """Pattern of (position, mark, length) inside one bar."""
    out, reached = [], 0
    for item in text.split(" / "):
        m = re.fullmatch(rf"(\d+): ([{marks}])(\d+)", item)
        if not m:
            raise ValueError("pattern")
        at, length = int(m[1]), int(m[3])
        if at < reached or length < 1 or at + length > 16:
            raise ValueError("pattern")
        out.append((at, m[2], length))
        reached = at + length
    return out


def layers(text):
    names = text.split(", ")
    if len(set(names)) != len(names) or not set(names) <= set(LAYERS):
        raise ValueError("plan")
    return names


def read_song(text):
    lines = [line.strip() for line in text.strip().split("\n")]
    head = [re.fullmatch(p, line) for p, line in zip(HEADER, lines, strict=False)]
    if len(head) < len(HEADER) or not all(head):
        missing = next((i for i, m in enumerate(head) if not m), len(head))
        raise ValueError("header" if missing < 7 else "pattern" if missing < 13 else "plan")
    if lines[-1] != "|]":
        raise ValueError("no ending")
    key = head[2][1]
    if key.removesuffix("m") not in FIFTHS:
        raise ValueError("header")
    instruments = head[6].groups()
    if not set(instruments) <= set(LEADS):
        raise ValueError("instruments")
    bells = [int(n) for n in head[10][1].split()]
    if any(b <= a for a, b in pairwise(bells)) or bells[-1] > 15:
        raise ValueError("pattern")
    song = {
        "key": key,
        "start": int(head[3][1]),
        "bpm": int(head[4][1]),
        "style": head[5][1],
        "instruments": instruments,
        "drums A": read_cell(head[7][1]),
        "drums B": read_cell(head[8][1]),
        "fill": read_cell(head[9][1]),
        "bells": bells,
        "bass": strokes(head[11][1], "rtf"),
        "strum": strokes(head[12][1], "x"),
        "intro": [pair(c) for c in re.findall(r"\[([^\]]*)\]", head[13][1])],
        "intro layers": layers(head[13][2]),
        "verses": [],
        "chords": [],
        "tune": [],
    }
    for line in lines[len(HEADER) : -1]:
        verse = re.fullmatch(r"verse ([a-z ]+?)(?: up (\d))?: (.+)", line)
        if verse and not song["tune"]:
            if verse[1] not in LEADS:
                raise ValueError("instruments")
            song["verses"].append((verse[1], int(verse[2] or 0), layers(verse[3])))
            continue
        bar = re.fullmatch(r"\d+ \[([^\]]*)\] (.+)", line)
        if not bar:
            raise ValueError("notation")
        song["chords"].append(pair(bar[1]))
        position, notes = 0 if song["tune"] else song["start"], []
        for item in bar[2].split(" / "):
            m = re.fullmatch(r"(\d+): (?:([=_^]?)([A-Ga-g])([,']*)|z)(\d+)", item)
            if not m:
                raise ValueError("notation")
            if int(m[1]) != position:
                raise ValueError("tune out of step")
            pitch = midi(m[2], m[3], m[4], key) if m[3] else None
            notes.append((position, pitch, int(m[5])))
            position += int(m[5])
        song["tune"].append(notes)
    if not song["verses"]:
        raise ValueError("plan")
    if not song["tune"]:
        raise ValueError("empty")
    lengths = [sum(n for _, _, n in bar) for bar in song["tune"]]
    song["pickup"] = len(lengths) > 1 and lengths[0] < 16 and lengths[0] + lengths[-1] == 16
    if any(n != 16 for n in (lengths[1:-1] if song["pickup"] else lengths)):
        raise ValueError("bar lengths")
    return song


def expand(song):
    """Unroll the plan into {part: [(start, pitch or drum sound, length)]} in sixteenths."""
    parts = {}
    tune, chords = song["tune"], song["chords"]
    span = len(tune) - song["pickup"]
    begin = len(song["intro"])
    total = begin + span * len(song["verses"])

    def add(part, at, what, length):
        parts.setdefault(part, []).append((at, what, length))

    def harmony(verse, bar, position):
        """Chord at a position, with the next verse's pickup laid over the last bar."""
        if song["pickup"]:
            if bar == span - 1 and position >= song["start"] and verse < len(song["verses"]) - 1:
                return chords[0][position // 8] or chords[-1][position // 8]
            return chords[bar + 1][position // 8]
        return chords[bar][position // 8]

    def play(bar, names, get, shift, fill, last):
        base = bar * 16
        for name in names:
            if name in ("second", "sparkle"):
                continue  # These follow the tune, below.
            if name.startswith("drums"):
                hits = song["fill"] if fill and song["fill"] else song[name]
                for sound, position in sorted(hits):
                    if not last or position == 0:
                        add("drums", base + position, sound, 1)
            elif name == "bells":
                for position in song["bells"][: 1 if last else None]:
                    add("bells", base + position, "J", 1)
            elif name == "pad":
                for half in (0, 8):
                    if (tones := get(half)) and not (last and half):
                        for tone in tones:
                            add(
                                "pad", base + half, 55 + (tone + shift - 55) % 12, 16 if last else 8
                            )
            else:
                for position, mark, length in song[name][: 1 if last else None]:
                    if last:
                        position, length = 0, 16
                    tones = get(position)
                    if not tones:
                        continue
                    if name == "bass":
                        tone = tones["rtf".index(mark)]
                        add("bass", base + position, 33 + (tone + shift - 33) % 12, length)
                    else:
                        for tone in tones:
                            add("strum", base + position, 55 + (tone + shift - 55) % 12, length)

    for i, pair_ in enumerate(song["intro"]):
        play(i, song["intro layers"], lambda p, c=pair_: c[p // 8], 0, i == begin - 1, False)
    for v, (lead, shift, names) in enumerate(song["verses"]):
        start = begin + v * span
        for bar in range(span):
            fill = bar % 8 == 7 or bar == span - 1
            last = start + bar == total - 1 and not song.get("open")
            play(start + bar, names, lambda p, b=bar, v=v: harmony(v, b, p), shift, fill, last)
        for i, notes in enumerate(tune):
            base = (start + i - song["pickup"]) * 16
            for position, pitch, length in notes:
                if pitch is None:
                    continue
                add(f"lead {lead}", base + position, pitch + shift, length)
                if "sparkle" in names:
                    add("sparkle", base + position, pitch + shift + 12, length)
                tones = chords[i][min(position, 15) // 8]
                if "second" in names and length >= 4 and tones:
                    below = next(p for p in range(pitch - 3, pitch - 16, -1) if p % 12 in tones)
                    add("second", base + position, below + shift, length)
    return parts, total


def song_features(song):
    notes = [n for bar in song["tune"] for n in bar]
    tune = [p for _, p, _ in notes if p is not None]
    fit = whole = 0
    for bar, pair_ in zip(song["tune"], song["chords"], strict=True):
        for position, pitch, length in bar:
            for t in range(position, position + length):
                tones = pair_[min(t, 15) // 8]
                if pitch is not None and tones:
                    whole += 1
                    fit += pitch % 12 in tones
    lengths = Counter(n for _, _, n in notes)
    count = sum(lengths.values())
    tonic = (STEPS[song["key"][0]] + song["key"].count("#") - song["key"].count("b")) % 12
    final = next((c for c in reversed(song["chords"][-1]) if c), None)
    kinds = {s for s, _ in song["drums A"] | song["drums B"]}
    sizes = [len(names) for _, _, names in song["verses"]]
    return {
        "bars": len(song["tune"]),
        "distinct_bars": len({str(b) for b in song["tune"]}) / len(song["tune"]),
        "chord_fit": fit / whole if whole else 0,
        "chords": len({tuple(c) for p in song["chords"] for c in p if c}),
        "ends_home": bool(tune and final) and tune[-1] % 12 == tonic and final[0] == tonic,
        "range": max(tune) - min(tune) if tune else 0,
        "length_entropy": -sum(c / count * math.log2(c / count) for c in lengths.values()),
        "backbone": {"K", "S"} <= kinds <= set(SOUNDS),
        "verses": len(sizes),
        "grows": len(sizes) > 1 and sizes[-1] > sizes[0],
        "uses_all": {"bass", "strum"} <= {n for _, _, names in song["verses"] for n in names}
        and any(n.startswith("drums") for _, _, names in song["verses"] for n in names),
    }


def steps(song):
    """The tune as intervals and length ratios, so neither key nor speed matters."""
    notes = [(p, n) for bar in song["tune"] for _, p, n in bar if p is not None]
    return [(b[0] - a[0], b[1] / a[1]) for a, b in pairwise(notes)]


def copied(song, refs):
    """Largest share of the tune found in one piece in any of the other tunes."""
    own = steps(song)
    match = (SequenceMatcher(None, own, r, autojunk=False).find_longest_match().size for r in refs)
    return max(match) / max(1, len(own))


def score_song(prompt, text, ended):
    """valid: reads, keeps time and is on request. musical: tune, chords, band and build-up."""
    result = {"valid": False, "musical": False}
    try:
        song = read_song(text)
        if len(song["tune"]) < 4:
            raise ValueError("too short")
        if REQUEST.search(prompt).groups() != (song["key"], song["style"]):
            raise ValueError("wrong key or beat")
        if not ended:
            raise ValueError("did not stop")
    except ValueError as error:
        result["failure"] = str(error)
        return result
    f = result["features"] = song_features(song)
    result["valid"] = True
    result["tune"] = (
        f["bars"] >= 8
        and f["distinct_bars"] >= 0.5
        and f["ends_home"]
        and f["range"] >= 7
        and f["length_entropy"] >= 0.7
        and f["chord_fit"] >= 0.6
        and f["chords"] >= 3
    )
    result["band"] = f["backbone"] and f["uses_all"] and f["grows"]
    result["musical"] = result["tune"] and result["band"]
    return result

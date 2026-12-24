"""Band text format: the four-voice moment format plus tempo, instruments and drums.

After the usual header come Q (quarter notes per minute), I (lead, bass, high and low
accompaniment) and D (beat style). Each bar gets a drum cell between the chord plan and the notes,
such as {K 0 8, S 4 12, H 0 4 8 12}: sounds, then positions in sixteenths. Uses only the standard
library, never repairs text, and leaves the notes to the four-voice reader and scorer.
"""

import re
from itertools import pairwise

from christmasgpt.voices import read_moments, score

# Kick, snare, closed and open hi-hat, ride, crash, high tom and floor tom.
SOUNDS = "KSHORCTF"
PROGRAMS = {
    "piano": 0,
    "harpsichord": 6,
    "bells": 9,
    "organ": 19,
    "accordion": 21,
    "guitar": 25,
    "bass guitar": 33,
    "double bass": 32,
    "violin": 40,
    "viola": 41,
    "cello": 42,
    "harp": 46,
    "strings": 48,
    "choir": 52,
    "trumpet": 56,
    "trombone": 57,
    "tuba": 58,
    "horn": 60,
    "brass": 61,
    "saxophone": 65,
    "oboe": 68,
    "bassoon": 70,
    "clarinet": 71,
    "flute": 73,
}
EXTRA = re.compile(r"Q:(\d{2,3})\nI:([a-z ]+), ([a-z ]+), ([a-z ]+), ([a-z ]+)\nD:([a-z]+)\n")
BAR = re.compile(r"(\d+ \[[^\]]*\]) \{([^}]*)\} (.+)")


def drum_cell(hits):
    """hits is a set of (sound, position)."""
    cells = []
    for sound in SOUNDS:
        spots = sorted(p for s, p in hits if s == sound)
        if spots:
            cells.append(f"{sound} " + " ".join(map(str, spots)))
    return "{" + ", ".join(cells) + "}"


def read_cell(text):
    """Strict inverse of drum_cell. Sounds may come in any order but only once."""
    hits, seen = set(), set()
    for cell in text.split(", ") if text else []:
        sound, *spots = cell.split(" ")
        if sound not in tuple(SOUNDS) or sound in seen or not spots:
            raise ValueError("drums")
        if not all(re.fullmatch(r"\d|1[0-5]", p) for p in spots):
            raise ValueError("drums")
        numbers = [int(p) for p in spots]
        if any(b <= a for a, b in pairwise(numbers)):
            raise ValueError("drums")
        seen.add(sound)
        hits |= {(sound, p) for p in numbers}
    return hits


def write_band(moments, bpm, instruments, style, drums):
    """Add the band parts to text made by write_moments."""
    lines = moments.split("\n")
    out = [*lines[:4], f"Q:{bpm}", "I:" + ", ".join(instruments), f"D:{style}"]
    for line, hits in zip(lines[4:-1], drums, strict=True):
        plan, notes = re.fullmatch(r"(\d+ \[[^\]]*\]) (.+)", line).groups()
        out.append(f"{plan} {drum_cell(hits)} {notes}")
    return "\n".join([*out, lines[-1]])


def split_band(text):
    """Return the plain four-voice text and the band parts, or raise ValueError."""
    lines = [line.strip() for line in text.strip().split("\n")]
    m = EXTRA.fullmatch("\n".join(lines[4:7]) + "\n")
    if not m:
        raise ValueError("band header")
    instruments = m.groups()[1:5]
    if not set(instruments) <= set(PROGRAMS):
        raise ValueError("instruments")
    drums, plain = [], lines[:4]
    for line in lines[7:]:
        if line == "|]":
            plain.append(line)
            continue
        bar = BAR.fullmatch(line)
        if not bar:
            raise ValueError("notation")
        drums.append(read_cell(bar[2]))
        plain.append(f"{bar[1]} {bar[3]}")
    parts = {"bpm": int(m[1]), "instruments": instruments, "style": m[6], "drums": drums}
    return "\n".join(plain), parts


def read_band(text):
    return read_moments(split_band(text)[0])


def drum_features(drums):
    bars = [d for d in drums if d]
    steady = [len(a & b) / len(a | b) for a, b in pairwise(bars)]
    sounds = {s for d in drums for s, _ in d}
    return {
        "drum_bars": len(bars) / max(1, len(drums)),
        "steady": sum(steady) / len(steady) if steady else 0,
        "distinct_drum_bars": len({frozenset(d) for d in bars}),
        "backbone": "K" in sounds and "S" in sounds,
        "hits": sum(map(len, drums)) / max(1, len(drums)),
    }


def score_band(prompt, text, ended):
    """valid: every part reads, fills its bars and is on request. musical: tune and drums too.

    The tune is judged exactly as in the four-voice studies. Drums must have kick and snare, play
    in most bars, hold a groove from bar to bar and still change now and then.
    """
    result = score(prompt, text, ended, read_band)
    if not result["valid"]:
        return result
    _, parts = split_band(text)
    asked = re.search(r"with a ([a-z]+) beat", prompt)
    if asked and asked[1] != parts["style"]:
        return {"valid": False, "musical": False, "failure": "wrong beat"}
    f = drum_features(parts["drums"])
    result["features"] |= f
    result["tune"] = result["musical"]
    result["groove"] = (
        f["backbone"]
        and f["drum_bars"] >= 0.75
        and 0.35 <= f["steady"] <= 0.98
        and f["distinct_drum_bars"] >= 3
    )
    result["musical"] = result["tune"] and result["groove"]
    return result

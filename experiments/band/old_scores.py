"""Tunes with the arranger's own chords and bass, from old music in PDMX.

Only scores whose composer field says traditional, anonymous or names someone long dead are read.
The metadata is not proof of rights: the odd modern song is labelled traditional.
"""

import csv
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from christmasgpt.midi import read_midi
from christmasgpt.song import chord
from christmasgpt.voices import FIFTHS, chord_name
from experiments.band.usable import OLD as CAROLS

ROOT = Path("data/band/pdmx")
OUT = Path("data/band/old.json")
OLD = re.compile(
    r"\btrad|\banon|folk ?(song|tune|dance)|joplin|sousa|johann strauss|offenbach|stephen foster"
    r"|chopin|grieg|dvo[rř][aá]k|brahms|bizet|tcha?ikovsk|schubert|schumann|mozart|haydn|beethoven"
    r"|vivaldi|telemann|playford|carolan|joseph lamb|turpin|waldteufel|supp[eé]|gottschalk"
    r"|burgm[uü]ller|clementi|diabelli|boccherini|rossini|verdi|susato|praetorius|pierpont",
    re.IGNORECASE,
)
# Known modern songs that carry a traditional label, and slow church music.
SKIP = re.compile(
    r"dirty old town|fields of athenry|wild mountain thyme|caledonia|hallelujah|ave (maria|verum)"
    r"|requiem|kyrie|gloria|sanctus|agnus|psalm|hymn|missa|motet|te deum|exercise|scale|arpeggio",
    re.IGNORECASE,
)
MAJOR = {v: k for k, v in FIFTHS.items() if -6 <= v <= 6}
MINOR = ("Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#", "G#", "D#")


def grid(ppq, notes, metres):
    """Notes as (start, end, pitch, track) in sixteenths, with the pickup's length."""
    kinds = [(at, 16 * a // b) for at, a, b in metres if 16 * a % b == 0]
    sizes = Counter()
    ends = [at for at, _ in kinds[1:]] + [max(n[1] for n in notes)]
    for (at, size), end in zip(kinds, ends, strict=True):
        sizes[size] += end - at
    if not sizes:
        raise ValueError("metre")
    main, span = sizes.most_common(1)[0]
    if main not in (8, 16) or span < 0.9 * sum(sizes.values()):
        raise ValueError("metre")
    first = 0
    if kinds[0][1] != main:
        if len(kinds) < 2:
            raise ValueError("metre")
        first = round(kinds[1][0] * 4 / ppq)
        if not 0 < first < main:
            raise ValueError("metre")
    out, off = [], 0
    for start, end, channel, _, pitch, _, track in notes:
        if channel == 9:
            continue
        a, b = start * 4 / ppq, end * 4 / ppq
        off += abs(a - round(a)) > 0.05
        out.append((round(a), max(round(a) + 1, round(b)), pitch, track))
    if not out or off > 0.02 * len(out):
        raise ValueError("fast or uneven notes")
    return sorted(out), first, main


def top_line(notes):
    """The highest part, one note at a time, and everything else."""
    tracks = {}
    for n in notes:
        tracks.setdefault(n[3], []).append(n)
    enough = {k: v for k, v in tracks.items() if len(v) >= 0.12 * len(notes)}
    lead = max(enough, key=lambda k: sum(n[2] for n in enough[k]) / len(enough[k]))
    line, rest, until = [], [n for n in notes if n[3] != lead], (0, 0)
    for n in sorted(tracks[lead], key=lambda n: (n[0], -n[2])):
        if line and n[0] == line[-1][0] or n[0] < until[0] and n[2] < until[1]:
            rest.append(n)
            continue
        line.append(n)
        until = (n[1], n[2])
    tune = []
    for i, (start, end, pitch, _) in enumerate(line):
        limit = line[i + 1][0] if i + 1 < len(line) else end
        end = min(end, limit)
        # Close the tiny gaps of staccato and rounding, keep real rests.
        tune.append((start, limit if 0 < limit - end <= 1 else end, pitch))
    return tune, rest


def facts(row):
    try:
        raw = (ROOT / "x" / row["mid"].lstrip("./")).read_bytes()
        ppq, notes, metres, keys = read_midi(raw)
        if len({k[1:] for k in keys}) != 1 or len(notes) < 24:
            raise ValueError("key change or too short")
        notes, first, _ = grid(ppq, notes, metres)
        cut_time = any(b == 2 for _, _, b in metres)
        if cut_time and first % 2 == 0 and all(n[0] % 2 == 0 for n in notes):
            # The half note is the beat, so in quarter-note terms it runs twice as fast.
            notes = [(a // 2, max(a // 2 + 1, b // 2), p, t) for a, b, p, t in notes]
            first //= 2
        tune, rest = top_line(notes)
        end = max(n[1] for n in tune)
        sharps = keys[0][1]
        major, minor = MAJOR[sharps], MINOR[sharps + 6]
        homes = {FIFTHS[major] * 7 % 12: major, FIFTHS[minor] * 7 % 12: minor + "m"}
        # Every other barline of 2/4 becomes the barline of 4/4.
        lead_in = (16 - first) % 16 if first else 0
        shift = lambda t: t + lead_in
        bars = {}
        for a, b, p in tune:
            a, b = shift(a), shift(b)
            while a < b:
                stop = min(b, (a // 16 + 1) * 16)
                bars.setdefault(a // 16, []).append((a % 16, p, stop - a))
                a = stop
        weights, lows = {}, {}
        low = Counter(n[3] for n in rest)
        for a, b, p, _ in [*rest, *((*n, -1) for n in tune)]:
            a, b = shift(a), shift(b)
            for t in range(a, b):
                cell = weights.setdefault(t // 8, Counter())
                cell[p % 12] += 1
                lows[t // 8] = min(lows.get(t // 8, 999), p)
        strokes = {}
        for a, _, p, _ in rest:
            a = shift(a)
            strokes.setdefault(a, []).append(p)
        real = len(rest) >= 0.4 * len(tune) and bool(low)
        return row | {
            "homes": {str(k): v for k, v in homes.items()},
            "start": lead_in,
            "bars": [bars.get(i, []) for i in range(shift(end - 1) // 16 + 1)],
            "chords": [
                [
                    chord_name(weights.get(2 * i + h), lows.get(2 * i + h, 0) % 12, major)
                    for h in (0, 1)
                ]
                for i in range(shift(end - 1) // 16 + 1)
            ]
            if real
            else None,
            "bass": [[k, min(v)] for k, v in sorted(strokes.items()) if min(v) < 55],
        }
    except (ValueError, IndexError, OSError, KeyError) as error:
        return {"error": str(error)[:30] or type(error).__name__}


def bass_pattern(item, first, count):
    """The one-bar bass figure the arranger used most, in the song format, or None."""
    figures = Counter()
    for i in range(first, first + count):
        hits, figure = [(a % 16, p) for a, p in item["bass"] if a // 16 == i], []
        for j, (at, pitch) in enumerate(hits):
            tones = chord(item["chords"][i][at // 8])
            if not tones or pitch % 12 not in tones[:3]:
                figure = []
                break
            following = hits[j + 1][0] if j + 1 < len(hits) else 16
            figure.append(f"{at}: {'rtf'[tones.index(pitch % 12)]}{following - at}")
        if len(figure) >= 2 and figure[0].startswith("0:"):
            figures[" / ".join(figure)] += 1
    if figures and figures.most_common(1)[0][1] >= max(2, 0.25 * count):
        return figures.most_common(1)[0][0]
    return None


def main():
    csv.field_size_limit(10**9)
    rows = []
    with (ROOT / "PDMX.csv").open() as f:
        for r in csv.DictReader(f):
            if r["subset:deduplicated"] != "True" or r["subset:no_license_conflict"] != "True":
                continue
            title = f"{r['title']} {r['song_name']}"
            old = OLD.search(r["composer_name"]) or title.lower().startswith("traditional music")
            carol = next((k for k, p in CAROLS.items() if re.search(p, title, re.IGNORECASE)), None)
            if carol or old and not SKIP.search(title):
                rows.append(
                    {"mid": r["mid"], "title": r["title"], "by": r["composer_name"], "carol": carol}
                )
    with ProcessPoolExecutor(6) as pool:
        out = list(pool.map(facts, rows, chunksize=50))
    good = [r for r in out if "error" not in r]
    OUT.write_text(json.dumps(good))
    print(
        "read", len(rows), "usable", len(good), "accompanied", sum(bool(r["chords"]) for r in good)
    )
    print(Counter(r["error"] for r in out if "error" in r).most_common(8))


if __name__ == "__main__":
    main()
